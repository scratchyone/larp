//! The cache's shape and the byte layout of its buffers, shared with the
//! shaders (`shaders/nrc_common.hlsli` states the same numbers; a test reads
//! that file and checks each one against these).
//!
//! Parameters are numbered once, the network's weights first and the hash
//! grid's features after them, and every per-parameter buffer (the half
//! copies the passes read, the float master weights and Adam's moments, the
//! gradients) is indexed by that number.

/// Levels of the multi-resolution hash grid.
pub const LEVELS: usize = 8;
/// Features stored per grid entry and level.
pub const FEATURES: usize = 2;
/// log2 of the entries per level.
pub const TABLE_LOG2: u32 = 16;
/// Entries per level.
pub const TABLE: usize = 1 << TABLE_LOG2;
/// Edge of a cell of the coarsest level, in world units (metres). Each finer
/// level halves it: 16 m down to 0.125 m over eight levels.
pub const COARSEST: f32 = 16.0;
/// Spherical-harmonic coefficients of the direction input (degree 4).
pub const SH: usize = 16;
/// Network input width: the grid's features, then the direction's SH.
pub const INPUT: usize = LEVELS * FEATURES + SH;
/// Hidden width.
pub const HIDDEN: usize = 64;
/// Output rows of the last layer: RGB and one row that is never trained
/// (kept at zero) so each row block stays a multiple of four.
pub const OUTPUT_ROWS: usize = 4;

/// The network's four weight matrices (row-major, `rows x cols`), in order:
/// input to the first hidden layer, two hidden to hidden, hidden to output.
/// No biases, as in a fully fused MLP.
pub const LAYERS: [(usize, usize); 4] = [
    (HIDDEN, INPUT),
    (HIDDEN, HIDDEN),
    (HIDDEN, HIDDEN),
    (OUTPUT_ROWS, HIDDEN),
];

/// Where each layer's weights start, in parameters.
pub const LAYER_AT: [usize; 4] = {
    let mut at = [0; 4];
    let mut i = 1;
    while i < 4 {
        at[i] = at[i - 1] + LAYERS[i - 1].0 * LAYERS[i - 1].1;
        i += 1;
    }
    at
};

/// The network's parameters (all four layers).
pub const MLP_PARAMS: usize = LAYER_AT[3] + LAYERS[3].0 * LAYERS[3].1;
/// Where the grid's features start, in parameters.
pub const GRID_AT: usize = MLP_PARAMS;
/// The grid's parameters.
pub const GRID_PARAMS: usize = LEVELS * TABLE * FEATURES;
/// Every parameter.
pub const PARAMS: usize = MLP_PARAMS + GRID_PARAMS;

/// Training samples per thread group of the training pass, one per thread.
pub const TRAIN_GROUP: usize = 32;
/// Samples per optimizer step: 16,384, so a frame of four steps trains on
/// 65,536 pixels, 1.8% of 2560x1440.
pub const BATCH: usize = 16_384;
/// Thread groups of the training pass per step; each writes its own slot of
/// the network's partial gradients.
pub const TRAIN_GROUPS: usize = BATCH / TRAIN_GROUP;
/// Threads per group of the optimizer pass.
pub const OPTIMIZE_GROUP: usize = 256;
/// Threads per group of the query pass.
pub const QUERY_GROUP: usize = 64;

/// Fixed-point scale of the grid's gradient sums (64-bit integer atomics):
/// 2^40, so a step's sum may reach 2^23 in either direction and one sample's
/// share is resolved to about 1e-12.
pub const GRID_GRAD_SCALE: f64 = (1u64 << 40) as f64;

/// Bytes of one training sample: position, direction and target radiance,
/// each a `float4` (w unused).
pub const SAMPLE_BYTES: usize = 48;
/// Bytes of one query: position and direction, each a `float4`.
pub const QUERY_BYTES: usize = 32;
/// Bytes of one answer: RGB radiance and 1.
pub const ANSWER_BYTES: usize = 16;

/// Bytes of the half-precision parameters every pass reads.
pub const HALF_BYTES: usize = PARAMS * 2;
/// Bytes of the optimizer's state: float master weights, then Adam's first
/// moments, then its second moments, `PARAMS` floats each.
pub const STATE_BYTES: usize = PARAMS * 4 * 3;
/// Bytes of the network's partial gradients, one slot of `MLP_PARAMS`
/// floats per training group.
pub const PARTIAL_BYTES: usize = TRAIN_GROUPS * MLP_PARAMS * 4;
/// Bytes of the grid's gradient sums, one 64-bit integer per grid parameter.
pub const GRID_GRAD_BYTES: usize = GRID_PARAMS * 8;

/// Relative L2 loss's term under the prediction squared.
pub const LOSS_EPSILON: f32 = 0.01;

/// Adam's settings. The step size is per part: the grid learns faster than
/// the network, as in instant-NGP.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Adam {
    pub lr_mlp: f32,
    pub lr_grid: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub epsilon: f32,
}

impl Default for Adam {
    fn default() -> Self {
        Adam {
            lr_mlp: 1e-2,
            lr_grid: 1e-2,
            beta1: 0.9,
            beta2: 0.99,
            epsilon: 1e-15,
        }
    }
}
