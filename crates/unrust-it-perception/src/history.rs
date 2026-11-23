//! 256-slot 1 kHz [`JointStateHistory`] ring buffer, LiDAR temporal sweep deskewing,
//! and Eye-in-Hand mmWave Radar Doppler ego-motion compensation.

use crate::calibration::MountedSensor;
use crate::error::PerceptionError;
use crate::observation::{CompensatedRadarDetection, LidarScan, RadarFrame};
use nalgebra::{DMatrix, Point3, Vector3};
use unrust_it::{MultiRobotModel, RobotError, TransformBuffer};

/// Fixed ring-buffer capacity of [`JointStateHistory`] (256 ms window at 1 kHz).
pub const JOINT_HISTORY_CAPACITY: usize = 256;

#[derive(Debug, Clone)]
struct HistorySlot {
    timestamp_s: f64,
    q: Vec<f64>,
    dq: Vec<f64>,
}

/// Pre-allocated 256-slot 1 kHz joint-state history ring buffer for zero-allocation
/// temporal interpolation and LiDAR/Radar ego-motion compensation.
#[derive(Debug, Clone)]
pub struct JointStateHistory {
    dof: usize,
    slots: Vec<HistorySlot>,
    head: usize,
    len: usize,
}

impl JointStateHistory {
    /// Pre-allocates all 256 slots for a `dof`-DOF system.
    pub fn new(dof: usize) -> Self {
        let slots = (0..JOINT_HISTORY_CAPACITY)
            .map(|_| HistorySlot {
                timestamp_s: 0.0,
                q: vec![0.0; dof],
                dq: vec![0.0; dof],
            })
            .collect();
        Self {
            dof,
            slots,
            head: 0,
            len: 0,
        }
    }

    /// Number of DOFs stored per entry.
    #[inline]
    pub fn dof(&self) -> usize {
        self.dof
    }

    /// Number of valid entries currently buffered (`0..=256`).
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when no samples have been pushed yet.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Pushes a new `(timestamp_s, q, dq)` sample in strictly zero heap allocations.
    pub fn push(&mut self, timestamp_s: f64, q: &[f64], dq: &[f64]) -> Result<(), PerceptionError> {
        if q.len() != self.dof || dq.len() != self.dof {
            return Err(PerceptionError::Robot(RobotError::WrongDof {
                expected: self.dof,
                actual: q.len(),
            }));
        }
        let slot = &mut self.slots[self.head];
        slot.timestamp_s = timestamp_s;
        slot.q.copy_from_slice(q);
        slot.dq.copy_from_slice(dq);
        self.head = (self.head + 1) % JOINT_HISTORY_CAPACITY;
        self.len = (self.len + 1).min(JOINT_HISTORY_CAPACITY);
        Ok(())
    }

    /// Chronological slot index for logical offset `i in 0..self.len`.
    #[inline]
    fn physical_index(&self, chronological_idx: usize) -> usize {
        let oldest = if self.len < JOINT_HISTORY_CAPACITY {
            0
        } else {
            self.head
        };
        (oldest + chronological_idx) % JOINT_HISTORY_CAPACITY
    }

    /// Oldest and newest timestamps currently stored in the ring buffer.
    pub fn time_span(&self) -> Option<(f64, f64)> {
        if self.len == 0 {
            return None;
        }
        let t0 = self.slots[self.physical_index(0)].timestamp_s;
        let t1 = self.slots[self.physical_index(self.len - 1)].timestamp_s;
        Some((t0, t1))
    }

    /// Zero-allocation linear interpolation of `(q, dq)` at `timestamp_s` in $O(\log N)$ time.
    ///
    /// Clamps cleanly to the oldest/newest entry when `timestamp_s` falls slightly outside the
    /// buffered window. Returns `false` if the history is empty.
    pub fn interpolate_into(
        &self,
        timestamp_s: f64,
        out_q: &mut [f64],
        out_dq: &mut [f64],
    ) -> bool {
        if self.len == 0 || out_q.len() < self.dof || out_dq.len() < self.dof {
            return false;
        }
        let first = &self.slots[self.physical_index(0)];
        if self.len == 1 || timestamp_s <= first.timestamp_s {
            out_q[..self.dof].copy_from_slice(&first.q);
            out_dq[..self.dof].copy_from_slice(&first.dq);
            return true;
        }
        let last = &self.slots[self.physical_index(self.len - 1)];
        if timestamp_s >= last.timestamp_s {
            out_q[..self.dof].copy_from_slice(&last.q);
            out_dq[..self.dof].copy_from_slice(&last.dq);
            return true;
        }

        // Binary search in chronological order `[0..self.len)`
        let mut lo = 0usize;
        let mut hi = self.len - 1;
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            let t_mid = self.slots[self.physical_index(mid)].timestamp_s;
            if t_mid <= timestamp_s {
                lo = mid;
            } else {
                hi = mid;
            }
        }

        let s0 = &self.slots[self.physical_index(lo)];
        let s1 = &self.slots[self.physical_index(hi)];
        let span = s1.timestamp_s - s0.timestamp_s;
        let alpha = if span > 1e-12 {
            ((timestamp_s - s0.timestamp_s) / span).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let inv = 1.0 - alpha;

        for k in 0..self.dof {
            out_q[k] = inv * s0.q[k] + alpha * s1.q[k];
            out_dq[k] = inv * s0.dq[k] + alpha * s1.dq[k];
        }
        true
    }
}

/// Pre-allocated scratch buffers for zero-allocation LiDAR deskewing and Radar Doppler compensation.
#[derive(Debug, Clone)]
pub struct EgoMotionScratch {
    /// Reusable forward-kinematics buffer.
    pub tf_buf: TransformBuffer,
    /// Temporary interpolated joint position vector.
    pub q_tmp: Vec<f64>,
    /// Temporary interpolated joint velocity vector.
    pub dq_tmp: Vec<f64>,
    /// Reusable `6 × dof` Jacobian scratchpad for Eye-in-Hand sensor velocity.
    pub jac_buf: DMatrix<f64>,
}

impl EgoMotionScratch {
    /// Allocates scratch buffers sized for `model`.
    pub fn new(model: &MultiRobotModel) -> Self {
        let dof = model.dof();
        Self {
            tf_buf: model.create_transform_buffer(),
            q_tmp: vec![0.0; dof],
            dq_tmp: vec![0.0; dof],
            jac_buf: DMatrix::zeros(6, dof),
        }
    }
}

/// Transforms a borrowed [`LidarScan`] into world-space SoA buffers `(out_x, out_y, out_z, out_valid)`
/// with per-point temporal deskewing for Eye-in-Hand LiDARs using [`JointStateHistory`].
///
/// Performs **zero heap allocations**. Returns the number of points written (`scan.points_xyz.len()`).
#[allow(clippy::too_many_arguments)]
pub fn deskew_lidar_scan_into(
    model: &MultiRobotModel,
    sensor: &MountedSensor,
    history: &JointStateHistory,
    scan_timestamp_s: f64,
    scan: &LidarScan<'_>,
    scratch: &mut EgoMotionScratch,
    out_x: &mut [f32],
    out_y: &mut [f32],
    out_z: &mut [f32],
    out_valid: &mut [u8],
) -> Result<usize, PerceptionError> {
    let n = scan.points_xyz.len();
    if out_x.len() < n || out_y.len() < n || out_z.len() < n || out_valid.len() < n {
        return Err(PerceptionError::InvalidCalibration(
            "output SoA slices smaller than LiDAR scan point count".into(),
        ));
    }
    if !scan.point_time_offsets_s.is_empty() && scan.point_time_offsets_s.len() != n {
        return Err(PerceptionError::InvalidCalibration(
            "LidarScan point_time_offsets_s length must be 0 or equal to points_xyz.len()".into(),
        ));
    }

    let base_t = scan_timestamp_s + sensor.dt_offset_s;

    // Eye-to-Hand (or static sweep without per-point offsets): single FK evaluation for entire scan.
    if !sensor.is_eye_in_hand || scan.point_time_offsets_s.is_empty() {
        if history.interpolate_into(base_t, &mut scratch.q_tmp, &mut scratch.dq_tmp) {
            model.forward_kinematics(&scratch.q_tmp, &mut scratch.tf_buf)?;
        }
        let pose = sensor.world_pose(&scratch.tf_buf);
        for i in 0..n {
            let p = scan.points_xyz[i];
            if p[0].is_finite() && p[1].is_finite() && p[2].is_finite() {
                let pw = pose.transform_point(&Point3::new(p[0] as f64, p[1] as f64, p[2] as f64));
                out_x[i] = pw.x as f32;
                out_y[i] = pw.y as f32;
                out_z[i] = pw.z as f32;
                out_valid[i] = 1;
            } else {
                out_x[i] = 0.0;
                out_y[i] = 0.0;
                out_z[i] = 0.0;
                out_valid[i] = 0;
            }
        }
        return Ok(n);
    }

    // Eye-in-Hand temporal deskewing: evaluate exact interpolated robot pose per point timestamp.
    let mut last_eval_t = f64::NAN;
    let mut pose = sensor.world_pose(&scratch.tf_buf);
    for i in 0..n {
        let p = scan.points_xyz[i];
        if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite()) {
            out_x[i] = 0.0;
            out_y[i] = 0.0;
            out_z[i] = 0.0;
            out_valid[i] = 0;
            continue;
        }
        let t_pt = base_t + (scan.point_time_offsets_s[i] as f64);
        if (t_pt - last_eval_t).abs() > 1e-6 || !last_eval_t.is_finite() {
            if history.interpolate_into(t_pt, &mut scratch.q_tmp, &mut scratch.dq_tmp) {
                model.forward_kinematics(&scratch.q_tmp, &mut scratch.tf_buf)?;
                pose = sensor.world_pose(&scratch.tf_buf);
            }
            last_eval_t = t_pt;
        }
        let pw = pose.transform_point(&Point3::new(p[0] as f64, p[1] as f64, p[2] as f64));
        out_x[i] = pw.x as f32;
        out_y[i] = pw.y as f32;
        out_z[i] = pw.z as f32;
        out_valid[i] = 1;
    }

    Ok(n)
}

/// Transforms a borrowed [`RadarFrame`] to world coordinates and compensates Eye-in-Hand
/// ego-motion Doppler velocity:
///
/// $$v_{r,\text{world}} = v_{r,\text{meas}} + \hat{\mathbf{u}}_w \cdot J_v(q)\dot{q}$$
///
/// where $\hat{\mathbf{u}}_w$ is the world unit vector from sensor origin to detection.
/// Performs **zero heap allocations**.
pub fn compensate_radar_frame_into(
    model: &MultiRobotModel,
    sensor: &MountedSensor,
    history: &JointStateHistory,
    frame_timestamp_s: f64,
    frame: &RadarFrame<'_>,
    scratch: &mut EgoMotionScratch,
    out_detections: &mut [CompensatedRadarDetection],
) -> Result<usize, PerceptionError> {
    let n = frame.detections.len();
    if out_detections.len() < n {
        return Err(PerceptionError::InvalidCalibration(
            "output detection slice smaller than RadarFrame detection count".into(),
        ));
    }

    let t_eval = frame_timestamp_s + sensor.dt_offset_s;
    let has_state = history.interpolate_into(t_eval, &mut scratch.q_tmp, &mut scratch.dq_tmp);
    if has_state {
        model.forward_kinematics(&scratch.q_tmp, &mut scratch.tf_buf)?;
    }
    let pose = sensor.world_pose(&scratch.tf_buf);
    let sensor_origin = pose.translation.vector;
    let v_sensor_world = if sensor.is_eye_in_hand && has_state {
        sensor.linear_velocity_world_with_scratch(
            model,
            &scratch.tf_buf,
            &scratch.dq_tmp,
            &mut scratch.jac_buf,
        )?
    } else {
        Vector3::zeros()
    };

    for (dst, det) in out_detections.iter_mut().take(n).zip(frame.detections.iter()) {
        let ps = Point3::new(
            det.position_sensor[0] as f64,
            det.position_sensor[1] as f64,
            det.position_sensor[2] as f64,
        );
        let pw = pose.transform_point(&ps);
        let ray = pw.coords - sensor_origin;
        let norm = ray.norm();
        let u_w = if norm > 1e-9 {
            ray / norm
        } else {
            Vector3::x()
        };
        let v_r_world = (det.radial_velocity_mps as f64) + u_w.dot(&v_sensor_world);
        *dst = CompensatedRadarDetection {
            position_world: [pw.x as f32, pw.y as f32, pw.z as f32],
            unit_ray_world: [u_w.x as f32, u_w.y as f32, u_w.z as f32],
            radial_velocity_world_mps: v_r_world as f32,
            rcs_dbsm: det.rcs_dbsm,
        };
    }

    Ok(n)
}
