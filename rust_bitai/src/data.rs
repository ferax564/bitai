/// Load binary data files exported by export_data.py.

use crate::bitops::Packed256;
use std::fs;

/// Dataset with packed 256-bit features.
pub struct PackedDataset {
    pub n_train: usize,
    pub n_test: usize,
    pub n_features: usize,
    pub n_classes: usize,
    pub train_x: Vec<Packed256>,
    pub train_y: Vec<u8>,
    pub test_x: Vec<Packed256>,
    pub test_y: Vec<u8>,
}

/// Dataset with unpacked byte features (one byte per binary feature).
pub struct UnpackedDataset {
    pub n_train: usize,
    pub n_test: usize,
    pub n_features: usize,
    pub n_classes: usize,
    pub train_x: Vec<Vec<i8>>,  // {-1, +1} representation
    pub train_y: Vec<u8>,
    pub test_x: Vec<Vec<i8>>,
    pub test_y: Vec<u8>,
}

/// Read a little-endian u32 from a byte slice.
fn read_u32(data: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        data[offset],
        data[offset + 1],
        data[offset + 2],
        data[offset + 3],
    ])
}

/// Read a little-endian u64 from a byte slice.
fn read_u64(data: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes([
        data[offset],
        data[offset + 1],
        data[offset + 2],
        data[offset + 3],
        data[offset + 4],
        data[offset + 5],
        data[offset + 6],
        data[offset + 7],
    ])
}

/// Load packed binary dataset from digits_256.bin.
pub fn load_packed(path: &str) -> PackedDataset {
    let data = fs::read(path).unwrap_or_else(|e| {
        panic!("Failed to read {}: {}\nRun `python export_data.py` first.", path, e)
    });

    let n_train = read_u32(&data, 0) as usize;
    let n_test = read_u32(&data, 4) as usize;
    let n_features = read_u32(&data, 8) as usize;
    let n_classes = read_u32(&data, 12) as usize;

    assert_eq!(n_features, 256, "Expected 256 features");

    let mut offset = 16;

    // Read packed train features: n_train × 4 × u64
    let mut train_x = Vec::with_capacity(n_train);
    for _ in 0..n_train {
        let mut packed = [0u64; 4];
        for w in 0..4 {
            packed[w] = read_u64(&data, offset);
            offset += 8;
        }
        train_x.push(packed);
    }

    // Read train labels
    let train_y: Vec<u8> = data[offset..offset + n_train].to_vec();
    offset += n_train;

    // Read packed test features
    let mut test_x = Vec::with_capacity(n_test);
    for _ in 0..n_test {
        let mut packed = [0u64; 4];
        for w in 0..4 {
            packed[w] = read_u64(&data, offset);
            offset += 8;
        }
        test_x.push(packed);
    }

    // Read test labels
    let test_y: Vec<u8> = data[offset..offset + n_test].to_vec();

    PackedDataset {
        n_train,
        n_test,
        n_features,
        n_classes,
        train_x,
        train_y,
        test_x,
        test_y,
    }
}

/// Load unpacked binary dataset from digits_256_unpacked.bin.
/// Converts {0, 1} → {-1, +1} for perceptron dot products.
pub fn load_unpacked(path: &str) -> UnpackedDataset {
    let data = fs::read(path).unwrap_or_else(|e| {
        panic!("Failed to read {}: {}\nRun `python export_data.py` first.", path, e)
    });

    let n_train = read_u32(&data, 0) as usize;
    let n_test = read_u32(&data, 4) as usize;
    let n_features = read_u32(&data, 8) as usize;
    let n_classes = read_u32(&data, 12) as usize;

    assert_eq!(n_features, 256, "Expected 256 features");

    let mut offset = 16;

    // Read train features: n_train × 256 bytes, convert {0,1} → {-1,+1}
    let mut train_x = Vec::with_capacity(n_train);
    for _ in 0..n_train {
        let row: Vec<i8> = data[offset..offset + n_features]
            .iter()
            .map(|&b| if b != 0 { 1i8 } else { -1i8 })
            .collect();
        train_x.push(row);
        offset += n_features;
    }

    // Read train labels
    let train_y: Vec<u8> = data[offset..offset + n_train].to_vec();
    offset += n_train;

    // Read test features
    let mut test_x = Vec::with_capacity(n_test);
    for _ in 0..n_test {
        let row: Vec<i8> = data[offset..offset + n_features]
            .iter()
            .map(|&b| if b != 0 { 1i8 } else { -1i8 })
            .collect();
        test_x.push(row);
        offset += n_features;
    }

    // Read test labels
    let test_y: Vec<u8> = data[offset..offset + n_test].to_vec();

    UnpackedDataset {
        n_train,
        n_test,
        n_features,
        n_classes,
        train_x,
        train_y,
        test_x,
        test_y,
    }
}
