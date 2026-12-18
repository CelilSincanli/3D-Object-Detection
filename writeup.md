# Writeup: 3D Object Detection (Mid-Term Project)

> TODO before submission: take the screenshots listed below, fill in the 10 vehicle examples and the
> precision / recall values, then remove this note.

## Settings per exercise

All settings are made in `loop_over_dataset.py`. The submitted file uses the settings of ID_S4_EX3.

| Exercise    | Sequence | `show_only_frames` | `exec_detection`                                                                     | `exec_visualization`                       |
|-------------|----------|--------------------|--------------------------------------------------------------------------------------|--------------------------------------------|
| ID_S1_EX1   | 2        | [0, 1]             | []                                                                                   | ['show_range_image']                       |
| ID_S1_EX2   | 3        | [0, 200]           | []                                                                                   | ['show_pcl']                               |
| ID_S2_EX1-3 | 1        | [0, 1]             | ['bev_from_pcl']                                                                     | []                                         |
| ID_S3_EX1-2 | 1        | [50, 51]           | ['bev_from_pcl', 'detect_objects']                                                   | ['show_objects_in_bev_labels_in_camera']   |
| ID_S4_EX1-2 | 1        | [50, 51]           | ['bev_from_pcl', 'detect_objects', 'validate_object_labels', 'measure_detection_performance'] | []                                |
| ID_S4_EX3   | 1        | [50, 150]          | ['bev_from_pcl', 'detect_objects', 'validate_object_labels', 'measure_detection_performance'] | ['show_detection_performance']    |

Model: `fpn_resnet` in all exercises. Steps that are not in `exec_detection` are loaded from the pre-computed
files in `results/`. Without these files, put all four steps into `exec_detection`.

---

## 1. Compute lidar point-cloud from range image

### ID_S1_EX1: range image channels

`student/objdet_pcl.py: show_range_image()`

- The range image of the TOP lidar is decompressed from `ri_return1`.
- The image covers 360 deg with the forward direction in the center column. It is cropped to the center half
  (+/- 90 deg).
- Negative values (no return) are set to 0.
- Range: scaled to 0..255 between min and max.
- Intensity: clipped to the 1 % and 99 % percentiles and scaled to 0..255 between them. Without this, a few
  retro-reflectors (license plates, traffic signs) set the maximum and the rest of the image is almost black.
- Range (top) and intensity (bottom) are stacked with `np.vstack` and converted to `uint8`.

![range image](img/range_image.png) <!-- TODO: screenshot, ID_S1_EX1 -->

### ID_S1_EX2: point-cloud in open3d

`student/objdet_pcl.py: show_pcl()`

The window is created once. The first frame uses `add_geometry`, all other frames `update_geometry`. The right
arrow key (262) moves to the next frame.

#### Vehicles with varying degrees of visibility

| #  | Screenshot                    | Distance / position | Visibility | Observations |
|----|-------------------------------|---------------------|------------|--------------|
| 1  | ![](img/pcl_vehicle_01.png)   | TODO                | TODO       | TODO         |
| 2  | ![](img/pcl_vehicle_02.png)   | TODO                | TODO       | TODO         |
| 3  | ![](img/pcl_vehicle_03.png)   | TODO                | TODO       | TODO         |
| 4  | ![](img/pcl_vehicle_04.png)   | TODO                | TODO       | TODO         |
| 5  | ![](img/pcl_vehicle_05.png)   | TODO                | TODO       | TODO         |
| 6  | ![](img/pcl_vehicle_06.png)   | TODO                | TODO       | TODO         |
| 7  | ![](img/pcl_vehicle_07.png)   | TODO                | TODO       | TODO         |
| 8  | ![](img/pcl_vehicle_08.png)   | TODO                | TODO       | TODO         |
| 9  | ![](img/pcl_vehicle_09.png)   | TODO                | TODO       | TODO         |
| 10 | ![](img/pcl_vehicle_10.png)   | TODO                | TODO       | TODO         |

#### Stable vehicle features

TODO: check each point against the screenshots above and keep only what you can see in them.

- **Rear and front bumper**: the flat, vertical surface facing the sensor returns a dense, continuous band of
  points, also at larger distance.
- **Wheels and tires**: short vertical arcs at the lower corners of the body, mainly on vehicles seen from the side.
- **Body outline (L-shape)**: a vehicle at an angle shows two perpendicular faces. The far side is missing because
  of self-occlusion.
- **Windows and windshield**: glass returns few or no points, so the cabin appears as a gap between roof and lower
  body.
- **Side mirrors**: small clusters next to the A-pillar on close vehicles.
- **Lidar shadow**: the ground behind each vehicle has no points, even when the vehicle itself has few points.
- In the intensity channel, license plates and tail-lights are the brightest parts of a vehicle.

---

## 2. Create birds-eye view from lidar PCL

`student/objdet_pcl.py: bev_from_pcl()`

### ID_S2_EX1: sensor coordinates to BEV coordinates

Discretization = `(lim_x[1] - lim_x[0]) / bev_height` = 50 m / 608 px. x becomes the image row; y is shifted by
`lim_y[0]` before the division, so no negative pixel coordinates occur.

### ID_S2_EX2: intensity layer

- Points are sorted by x, y and -z with `np.lexsort`; `np.unique` on (x, y) keeps the top-most point per cell and
  returns `counts` for the density layer.
- Intensity is clipped to `lim_r[1]` (1.0) and normalized with the min / max of the kept points.

![intensity layer](img/bev_intensity.png) <!-- TODO: screenshot, ID_S2_EX2 (uncomment step 5) -->

### ID_S2_EX3: height layer

The height of the top-most point per cell is divided by `lim_z[1] - lim_z[0]`.

![height layer](img/bev_height.png) <!-- TODO: screenshot, ID_S2_EX3 (uncomment step 3) -->

---

## 3. Model-based object detection in BEV image

`student/objdet_detect.py`

### ID_S3_EX1: fpn_resnet

Configuration, model and output decoding follow [SFA3D](https://github.com/maudzung/SFA3D) (`sfa/test.py`):
ResNet-18 with a keypoint feature pyramid and the heads `hm_cen`, `cen_offset`, `direction`, `z_coor`, `dim`.
`hm_cen` and `cen_offset` pass through a sigmoid, then `decode()` and `post_processing()`. Only class 1 (vehicles)
is kept.

### ID_S3_EX2: 3D bounding boxes

```
x   = bev_y / bev_height * (lim_x[1] - lim_x[0]) + lim_x[0]
y   = bev_x / bev_width  * (lim_y[1] - lim_y[0]) + lim_y[0]
z   = z + lim_z[0]
w   = bev_w / bev_width  * (lim_y[1] - lim_y[0])
l   = bev_l / bev_height * (lim_x[1] - lim_x[0])
yaw = -yaw
```

This is the inverse of `project_detections_into_bev()` in `misc/objdet_tools.py`. Output format:
`[class-id, x, y, z, h, w, l, yaw]`.

![detections](img/detections_fpn_resnet.png) <!-- TODO: screenshot, ID_S3 -->

---

## 4. Performance evaluation for object detection

`student/objdet_eval.py`

### ID_S4_EX1: IoU

For every valid label and every detection, `tools.compute_box_corners()` gives the box corners, which are used as
Shapely polygons. IoU = intersection area / union area. Detections with IoU > `min_iou` (0.5) are stored in
`matches_lab_det`. Each label with at least one match counts as one true positive, and the match with the max. IoU
is kept.

In the starter code, `max(matches_lab_det, key=itemgetter(1))` selected the match with the largest x-deviation.
It is changed to `itemgetter(0)` (IoU).

### ID_S4_EX2: false negatives and false positives

- all positives = number of valid labels
- false negatives = all positives - true positives
- false positives = number of detections - true positives

### ID_S4_EX3: precision and recall

Summed over all frames:

- precision = TP / (TP + FP)
- recall = TP / (TP + FN)

Sequence 1, frames 50-150, fpn_resnet:

| Metric    | Value |
|-----------|-------|
| precision | TODO  |
| recall    | TODO  |

![performance](img/detection_performance.png) <!-- TODO: screenshot, ID_S4_EX3 -->

With `configs_det.use_labels_as_objects = True` the labels are used as detections, and precision and recall
are both 1.0.
