//! Sensor calibration, Eye-to-Hand / Eye-in-Hand mounting, and SIMD ray tables
//! for [`unrust_it`].
//!
//! # Phase 4, Milestone 4A Scope
//! - [`CalibrationBundle`] parsers & serializers for **TOML**, **JSON**, and **OpenCV/ROS XML**
//!   (`roxmltree`).
//! - Exact `f64` intrinsics for **Pinhole**, **Brown-Conrady**, and **Kannala-Brandt** cameras,
//!   2D/3D **LiDAR** beam tables, and **mmWave Radar** FOV/Doppler models with per-sensor
//!   `dt_offset_s`.
//! - Automatic mounting into [`unrust_it::MultiRobotModel`] as **Eye-to-Hand** (world/fixture)
//!   or **Eye-in-Hand** (moving link with analytical Jacobian velocity).
//! - Load-time precomputation of `wide::f32x8`-padded SoA [`RayLutF32`] tables.

pub mod calibration;
pub mod error;
pub mod intrinsics;
pub mod ray_lut;

pub use calibration::{
    CalibrationBundle, MountedSensor, MountedSensorRig, SensorCalibration, SensorMount,
    SensorPoseSpec, CALIBRATION_SCHEMA_VERSION,
};
pub use error::PerceptionError;
pub use intrinsics::{
    CameraIntrinsics, CameraModel, LidarIntrinsics, RadarIntrinsics, SensorIntrinsics,
};
pub use ray_lut::RayLutF32;
