//! Input features used by the cost function
//!
//! Provides asynchronous access to all features used to calculate the
//! cost of a path. Features provides read-only support and is intended
//! to be shared among multiple route searches. It is async to allow
//! multiple routes to move concurrently while minimizing the impact
//! of waiting on reading data.
//!
//! We currently only support Zarr store, but we might expand for other
//! storage types in the future.
//!
//! We also provide the Lazy Subset resource to minimize redundant
//! I/O. See the module documentation for more details.
//!
//! Some assumptions to keep in mind:
//! - AsyncLazySubset must be shareable with concurrent tasks.
//! - Currently we support a single storage, but we might expand in the future
//!   to allow combining multiple stores.
//! - We might have more variables than needed in a store for a particular
//!   case. So the lazy load on demand can reduce significantly I/O.
//! - I believe that there is no restriction from Zarr conventions that
//!   variables in the store can have different chunk shapes.

mod lazy_subset;
#[cfg(test)]
mod samples;

use std::collections::BTreeSet;
use std::future::Future;
use std::sync::Arc;

use futures::future::try_join_all;
use object_store::local::LocalFileSystem;
use tracing::{debug, trace};
use zarrs::array::{Array, ArraySubset};
use zarrs::storage::AsyncReadableListableStorage;
use zarrs_object_store::AsyncObjectStore;

use crate::error::{Error, Result};
pub(crate) use lazy_subset::AsyncLazyElement;
pub(crate) use lazy_subset::AsyncLazySubset;

/// A multi-dimensional array of feature values
pub(crate) type FeatureArray<T> = ndarray::ArrayD<T>;

/// A source of named feature layers with async, per-variable access
pub(crate) trait FeatureSource: Send + Sync {
    /// Element type of the feature arrays this source yields
    type Elem;

    /// Fetch the feature array registered under `varname`
    ///
    /// Every variable resolves to an array of the same shape, so callers
    /// may combine results from different variables element-wise without
    /// re-checking shapes.
    fn get(&self, varname: &str) -> impl Future<Output = Result<FeatureArray<Self::Elem>>> + Send;
}

/// Input features used by the cost function.
///
/// Provides access to all input features used by the cost function.
/// This is intended to be shared among multiple routes, so it is
/// read-only and async.
///
/// Currently works with Zarrs storage only.
pub(super) struct Features {
    /// Async readable storage holding the features.
    #[allow(dead_code)]
    storage: AsyncReadableListableStorage,
}

impl Features {
    pub(super) fn open<P: AsRef<std::path::Path>>(path: P) -> Result<Self> {
        debug!("Opening features at {:?}", path.as_ref());

        let store = LocalFileSystem::new_with_prefix(path)?;
        let storage: AsyncReadableListableStorage = Arc::new(AsyncObjectStore::new(store));

        Ok(Self { storage })
    }

    /// Return the common `(name, length)` pairs in storage order.
    ///
    /// Read only metadata, once per distinct name, concurrently. Sorting the
    /// names makes mismatch reports deterministic even for unordered inputs.
    /// Data types and chunk layouts may differ.
    ///
    /// # Note
    ///
    /// Dimension names, lengths and ordering are validated because
    /// subsets and cost calculations rely on positional indexing.
    /// However, matching dimensions do not guarantee coordinate
    /// alignment. Coordinate values and their ordering are not checked.
    ///
    /// # Errors
    ///
    /// Returns an error if no names are supplied, a feature cannot be opened,
    /// an axis is unnamed, or the ordered dimensions differ.
    #[allow(dead_code, reason = "Pending async scenario initialization")]
    pub(super) async fn consistent_dimensions<'a>(
        &self,
        names: impl IntoIterator<Item = &'a str>,
    ) -> Result<Vec<(String, u64)>> {
        let names: BTreeSet<_> = names.into_iter().collect();
        debug!(count = names.len(), "Checking feature dimensions");
        let features = try_join_all(names.into_iter().map(|name| async move {
            let array = Array::async_open(self.storage.clone(), &format!("/{name}"))
                .await
                .map_err(|source| Error::FeatureMetadata {
                    variable: name.to_owned(),
                    source,
                })?;
            let axis_names = array.dimension_names().as_deref().unwrap_or_default();
            let mut dimensions = Vec::with_capacity(array.shape().len());
            for (axis, &length) in array.shape().iter().enumerate() {
                let axis_name = axis_names
                    .get(axis)
                    .and_then(Option::as_deref)
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| Error::UnnamedFeatureDimension {
                        variable: name.to_owned(),
                        axis,
                    })?;
                dimensions.push((axis_name.to_owned(), length));
            }
            trace!(feature = name, ?dimensions, "Retrieved feature dimensions");
            Ok::<_, Error>((name, dimensions))
        }))
        .await?;

        let mut features = features.into_iter();
        let (reference, reference_dimensions) =
            features.next().ok_or(Error::NoFeaturesRequested)?;
        for (variable, dimensions) in features {
            if dimensions != reference_dimensions {
                return Err(Error::InconsistentFeatureDimensions {
                    reference: reference.to_owned(),
                    reference_dimensions,
                    variable: variable.to_owned(),
                    dimensions,
                });
            }
        }
        debug!(dimensions = ?reference_dimensions, "Confirmed consistent feature dimensions");
        Ok(reference_dimensions)
    }

    /// Creates an `AsyncLazySubset` over the requested region
    ///
    /// The returned subset provides cached, async access to any variable within
    /// the specified region. Variables are loaded lazily on first access and
    /// converted to the requested element type `T` (f32 or f64) regardless of
    /// their on-disk data type.
    ///
    /// No I/O is performed at construction time; data is fetched on the first
    /// call to [`AsyncLazySubset::get`].
    ///
    /// Intended to support efficient access of [`Features`] such
    /// as for calculating cost functions based on multiple variables.
    ///
    /// # Arguments
    ///
    /// * `subset` – The rectangular region to expose, expressed as an
    ///   [`ArraySubset`]. May extend beyond the source array boundaries;
    ///   out-of-bounds cells will be filled with `NaN`.
    ///
    /// # Type Parameters
    ///
    /// * `T` – The working element type for the subset. Must implement
    ///   [`AsyncLazyElement`], which is satisfied by `f32` and `f64`.
    ///   All on-disk numeric types are converted to `T` via `f64` as
    ///   a lossless intermediary.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use zarrs::array::ArraySubset;
    ///
    /// let features = Features::open("path/to/zarr").unwrap();
    /// let region = ArraySubset::new_with_start_shape(vec![0, 0], vec![8, 8]).unwrap();
    ///
    /// // All variables returned as f32, regardless of on-disk type
    /// let subset: AsyncLazySubset<f32> = features.lazy_subset(region).await;
    /// let elevation = subset.get("elevation").await.unwrap();
    ///
    /// // Or request f64 for higher precision
    /// let subset = features.lazy_subset::<f64>(region).await;
    /// ```
    #[allow(dead_code)]
    pub(super) async fn lazy_subset<T: AsyncLazyElement>(
        &self,
        subset: ArraySubset,
    ) -> AsyncLazySubset<T> {
        AsyncLazySubset::<T>::new(Arc::clone(&self.storage), subset)
    }
}

#[cfg(test)]
mod test {
    use zarrs::array::ArraySubset;

    use super::Features;
    use super::samples::{FeatureDataType, FeaturesTestBuilder, LayerConfig};
    use crate::error::Error;

    /// Create layers with different ranks, extents, types and chunk layouts.
    fn dimensions_fixture() -> (tempfile::TempDir, Features) {
        let (tmp, storage) = FeaturesTestBuilder::new()
            .dimensions(&[2, 3, 4, 5, 6])
            .chunks(&[2, 3, 4, 5, 1])
            .layer(LayerConfig::ones("A"))
            .layer(
                LayerConfig::ones("B")
                    .with_dtype(FeatureDataType::Int16)
                    .with_chunks(&[2, 3, 4, 5, 3]),
            )
            .layer(LayerConfig::ones("short").with_dimensions(&[2, 3, 4, 5, 1]))
            .layer(
                LayerConfig::ones("lower_rank")
                    .with_dimensions(&[2, 3, 4, 5])
                    .with_chunks(&[2, 3, 4, 5]),
            )
            .build()
            .unwrap();
        (tmp, Features { storage })
    }

    /// Only requested dimensions matter, not chunking, data type or repeated names.
    #[tokio::test]
    async fn consistent_dimensions_preserves_selected_axes() {
        let (_tmp, features) = dimensions_fixture();
        let dimensions = features
            .consistent_dimensions(["B", "A", "B"])
            .await
            .unwrap();
        assert_eq!(
            dimensions,
            [
                ("dim_0".into(), 2),
                ("dim_1".into(), 3),
                ("dim_2".into(), 4),
                ("dim_3".into(), 5),
                ("dim_4".into(), 6),
            ]
        );
        let single = features
            .consistent_dimensions(["lower_rank"])
            .await
            .unwrap();
        assert_eq!(single, dimensions[..4]);
    }

    /// Report both names and full shapes for unequal extents or ranks.
    #[tokio::test]
    async fn consistent_dimensions_reports_mismatches() {
        let (_tmp, features) = dimensions_fixture();
        for (name, expected) in [
            ("short", vec![2, 3, 4, 5, 1]),
            ("lower_rank", vec![2, 3, 4, 5]),
        ] {
            let error = features
                .consistent_dimensions([name, "A"])
                .await
                .unwrap_err();
            assert!(matches!(error, Error::InconsistentFeatureDimensions {
                reference, reference_dimensions, variable, dimensions
            } if reference == "A" && reference_dimensions.iter().map(|d| d.1).eq([2, 3, 4, 5, 6])
                && variable == name && dimensions.iter().map(|d| d.1).eq(expected)));
        }
    }

    /// A square grid hides swapped axes from a shape-only comparison.
    #[tokio::test]
    async fn consistent_dimensions_rejects_swapped_or_unnamed_axes() {
        use std::sync::Arc;
        use zarrs::array::{ArrayBuilder, data_type};
        use zarrs::filesystem::FilesystemStore;

        let (tmp, storage) = FeaturesTestBuilder::new()
            .dimensions(&[2, 2])
            .chunks(&[2, 2])
            .layer(LayerConfig::ones("A"))
            .build()
            .unwrap();
        let features = Features { storage };
        let store = Arc::new(FilesystemStore::new(tmp.path()).unwrap());
        for (path, names) in [
            ("/swapped", Some(vec![Some("dim_1"), Some("dim_0")])),
            ("/unnamed", None),
            ("/partial", Some(vec![Some("x"), None])),
        ] {
            ArrayBuilder::new(vec![2, 2], vec![2, 2], data_type::float32(), 0.0_f32)
                .dimension_names(names)
                .build(store.clone(), path)
                .unwrap()
                .store_metadata()
                .unwrap();
        }
        assert!(matches!(
            features.consistent_dimensions(["A", "swapped"]).await,
            Err(Error::InconsistentFeatureDimensions { .. })
        ));

        for (name, expected_axis) in [("unnamed", 0), ("partial", 1)] {
            assert!(matches!(
                features.consistent_dimensions([name]).await,
                Err(Error::UnnamedFeatureDimension { variable, axis })
                    if variable == name && axis == expected_axis
            ));
        }
    }

    /// Distinguish an empty request from a named feature that cannot be opened.
    #[tokio::test]
    async fn consistent_dimensions_rejects_empty_or_missing_features() {
        let (_tmp, features) = dimensions_fixture();
        assert!(matches!(
            features.consistent_dimensions([]).await,
            Err(Error::NoFeaturesRequested)
        ));
        assert!(matches!(
            features.consistent_dimensions(["A", "missing"]).await,
            Err(Error::FeatureMetadata { variable, .. }) if variable == "missing"
        ));
    }

    /// Verify that `Features::lazy_subset()` produces an `AsyncLazySubset`
    /// that correctly loads data from the underlying store. Tests both a
    /// constant-filled layer and a sequentially-filled layer to confirm
    /// that the subset reads from the right variable and spatial region.
    #[tokio::test]
    async fn lazy_subset_returns_correct_data() {
        let (tmp, _storage) = FeaturesTestBuilder::new()
            .dimensions(&[8, 8])
            .chunks(&[4, 4])
            .layer(LayerConfig::constant("A", 5.0))
            .layer(LayerConfig::sequential("B"))
            .build()
            .unwrap();

        let features = Features::open(tmp.path()).unwrap();
        let subset = ArraySubset::new_with_start_shape(vec![0, 0], vec![4, 4]).unwrap();
        let lazy = features.lazy_subset::<f32>(subset).await;

        let a = lazy.get("A").await.unwrap();
        assert_eq!(a.shape(), &[4, 4]);
        assert!(a.iter().all(|&v| v == 5.0));

        let b = lazy.get("B").await.unwrap();
        assert_eq!(b.shape(), &[4, 4]);
        assert_eq!(b[[0, 0]], 1.0);
        assert_eq!(b[[0, 3]], 4.0);
    }

    /// Ensure that when `Features::lazy_subset()` is given a region that
    /// extends beyond the source array boundaries, out-of-bounds cells are
    /// filled with NaN while in-bounds cells retain their original values.
    /// This confirms that the padding logic in `AsyncLazySubset` is
    /// correctly wired through the `Features` API.
    #[tokio::test]
    async fn lazy_subset_pads_out_of_bounds() {
        let (tmp, _storage) = FeaturesTestBuilder::new()
            .dimensions(&[4, 4])
            .chunks(&[2, 2])
            .layer(LayerConfig::ones("A"))
            .build()
            .unwrap();

        let features = Features::open(tmp.path()).unwrap();
        let subset = ArraySubset::new_with_start_shape(vec![0, 0], vec![6, 6]).unwrap();
        let lazy = features.lazy_subset::<f32>(subset).await;

        let data = lazy.get("A").await.unwrap();
        assert_eq!(data.shape(), &[6, 6]);
        assert_eq!(data[[0, 0]], 1.0);
        assert!(data[[5, 5]].is_nan());
    }

    /// Validates that an `AsyncLazySubset` obtained from `Features::lazy_subset()`
    /// can be safely shared across multiple concurrent tokio tasks.
    ///
    /// Spawns 8 tasks that simultaneously load two different variables ("A" and "B")
    /// from the same `AsyncLazySubset` instance, verifying that every task receives
    /// the correct, identical result for its variable regardless of scheduling order.
    #[tokio::test(flavor = "multi_thread")]
    async fn features_lazy_subset_concurrent_access() {
        use super::samples::{FeaturesTestBuilder, LayerConfig};
        use std::sync::Arc;
        use zarrs::array::ArraySubset;

        let (_tmp, _storage) = FeaturesTestBuilder::new()
            .dimensions(&[4, 4])
            .chunks(&[2, 2])
            .layer(LayerConfig::constant("A", 5.0))
            .layer(LayerConfig::sequential("B"))
            .build()
            .unwrap();

        let features = Features::open(_tmp.path()).unwrap();
        let subset = ArraySubset::new_with_start_shape(vec![0, 0], vec![4, 4]).unwrap();
        let lazy = Arc::new(features.lazy_subset(subset).await);

        let handles: Vec<_> = (0..8)
            .map(|i| {
                let lazy = Arc::clone(&lazy);
                let var = if i % 2 == 0 { "A" } else { "B" };
                let var_owned = var.to_string();
                tokio::spawn(async move {
                    let data = lazy.get(&var_owned).await;
                    (var_owned, data)
                })
            })
            .collect();

        let mut a_results = vec![];
        let mut b_results = vec![];
        for h in handles {
            let (var, data) = h.await.expect("task panicked");
            let data = data.unwrap();
            match var.as_str() {
                "A" => a_results.push(data),
                "B" => b_results.push(data),
                _ => panic!("unexpected variable {var}"),
            }
        }

        assert_eq!(a_results.len(), 4);
        assert_eq!(b_results.len(), 4);

        // All A results should be constant 5.0
        for r in &a_results {
            assert!(r.iter().all(|&v| v == 5.0));
        }
        for r in &a_results[1..] {
            assert_eq!(r, &a_results[0]);
        }

        // All B results should be sequential 1..=16
        let expected_b: Vec<f32> = (1..=16).map(|x| x as f32).collect();
        for r in &b_results {
            let flat: Vec<f32> = r.iter().copied().collect();
            assert_eq!(flat, expected_b);
        }
        for r in &b_results[1..] {
            assert_eq!(r, &b_results[0]);
        }
    }
}
