//! Borrowed zero-copy sensor observation views (`SensorObservation<'a>`) for
//! RGB-D cameras, 2D/3D LiDAR scans, and mmWave Doppler radar frames.

/// Raw 16-bit depth image view (e.g., RealSense / Orbbec / Azure Kinect `DepthU16`).
#[derive(Debug, Clone, Copy)]
pub struct DepthU16<'a> {
    /// Image width in pixels.
    pub width: usize,
    /// Image height in pixels.
    pub height: usize,
    /// Row-major raw depth pixels (`len >= width * height`).
    pub data: &'a [u16],
    /// Metric scale factor converting raw `u16` counts to meters (e.g. `0.001`).
    pub depth_scale: f32,
}

/// Metric 32-bit float depth image view (`DepthF32`, values in meters).
#[derive(Debug, Clone, Copy)]
pub struct DepthF32<'a> {
    /// Image width in pixels.
    pub width: usize,
    /// Image height in pixels.
    pub height: usize,
    /// Row-major metric depth pixels in meters (`len >= width * height`).
    pub data: &'a [f32],
}

/// Organized 3D point cloud in sensor coordinates (`width × height`).
#[derive(Debug, Clone, Copy)]
pub struct OrganizedCloud<'a> {
    /// Grid width.
    pub width: usize,
    /// Grid height.
    pub height: usize,
    /// Row-major `[x, y, z]` sensor-frame points in meters.
    pub points_xyz: &'a [[f32; 3]],
}

/// Borrowed 2D or 3D LiDAR sweep with optional per-point timestamp offsets for motion deskewing.
#[derive(Debug, Clone, Copy)]
pub struct LidarScan<'a> {
    /// Sensor-frame `[x, y, z]` return points in meters.
    pub points_xyz: &'a [[f32; 3]],
    /// Per-point relative timestamp offset in seconds relative to [`SensorObservation::timestamp_s`].
    ///
    /// When empty, all points are treated as simultaneous (`offset = 0.0`).
    pub point_time_offsets_s: &'a [f32],
}

/// Single raw mmWave radar detection in sensor coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RadarDetection {
    /// 3D detection position `[x, y, z]` in the sensor frame (meters).
    pub position_sensor: [f32; 3],
    /// Measured radial Doppler velocity along sensor-to-target ray (m/s; positive = receding).
    pub radial_velocity_mps: f32,
    /// Radar cross-section / signal strength in dBsm.
    pub rcs_dbsm: f32,
}

/// Borrowed mmWave radar detection frame.
#[derive(Debug, Clone, Copy)]
pub struct RadarFrame<'a> {
    /// Slice of detections captured at [`SensorObservation::timestamp_s`].
    pub detections: &'a [RadarDetection],
}

/// Ego-motion compensated radar detection in world coordinates.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CompensatedRadarDetection {
    /// 3D detection position `[x, y, z]` in world coordinates (meters).
    pub position_world: [f32; 3],
    /// Unit vector pointing from the sensor origin toward the detection in world coordinates.
    pub unit_ray_world: [f32; 3],
    /// World-frame radial velocity $v_{r,\text{world}} = v_{r,\text{meas}} + \hat{\mathbf{u}}_w \cdot J_v(q)\dot{q}$ (m/s).
    pub radial_velocity_world_mps: f32,
    /// Radar cross-section in dBsm.
    pub rcs_dbsm: f32,
}

/// Zero-copy sensor payload union.
#[derive(Debug, Clone, Copy)]
pub enum ObservationPayload<'a> {
    /// 16-bit depth image.
    DepthU16(DepthU16<'a>),
    /// 32-bit metric depth image.
    DepthF32(DepthF32<'a>),
    /// Organized sensor-frame point cloud.
    OrganizedCloud(OrganizedCloud<'a>),
    /// 2D/3D LiDAR scan with optional per-point sweep timestamps.
    LidarScan(LidarScan<'a>),
    /// mmWave Doppler radar detection frame.
    RadarFrame(RadarFrame<'a>),
}

/// Borrowed sensor measurement stamped with hardware capture time.
#[derive(Debug, Clone, Copy)]
pub struct SensorObservation<'a> {
    /// Sensor identifier matching [`crate::MountedSensor::id`].
    pub sensor_id: &'a str,
    /// Hardware capture timestamp in seconds (before applying `sensor.dt_offset_s`).
    pub timestamp_s: f64,
    /// Borrowed zero-copy payload.
    pub payload: ObservationPayload<'a>,
}
