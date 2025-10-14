#!/usr/bin/env python3
import os
import time
import math
import threading
import random

import rospy
from std_msgs.msg import String, Bool
from sensor_msgs.msg import NavSatFix
from mavros_msgs.msg import Waypoint, WaypointReached
from mavros_msgs.srv import WaypointPush, WaypointClear, SetMode, WaypointPull

import cv2
import piexif
from PIL import Image  # use Pillow for robust JPEG saving
from geopy.distance import geodesic
from geopy import Point

os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")

SAVE_DIR = "/home/raft/jakrif_ws/src/object_detection/camera_imgs"


class AirdropSurveyAndImageCapture:
    def __init__(self):
        rospy.init_node('survey_and_geotagging_node', anonymous=True)

        os.makedirs(SAVE_DIR, exist_ok=True)

        self.set_mode_client = rospy.ServiceProxy("/mavros/set_mode", SetMode)
        rospy.Subscriber('/task_command', String, self.task_command_callback)

        self.frame_counter = 0
        self.latest_latitude = None
        self.latest_longitude = None
        self.latest_altitude = None
        self.prev_latitude = None
        self.prev_longitude = None
        self.last_direction_deg = 0.0
        self.waypoints_reached = 0
        self.total_waypoints = 0
        self.cmd = None
        self.secondary_mission_started = False  # guard for post-survey random zig-zag mission

        # Camera init
        self.cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 3840)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 2160)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        if not self.cap.isOpened():
            raise Exception("Failed to open camera")
        for _ in range(5):
            self.cap.read()

        # Latest frame buffer
        self.latest_frame = None
        self.frame_lock = threading.Lock()
        self.frame_timer = rospy.Timer(rospy.Duration(0.1), self._poll_camera_frame)  # 10 Hz

        self.task_command_pub = rospy.Publisher('/task_status', Bool, queue_size=10)

        
        rospy.Subscriber("/mavros/global_position/raw/fix", NavSatFix, self.gps_callback)
        rospy.Subscriber('/mavros/mission/reached', WaypointReached, self.waypoint_reached_callback)

        #rospy.on_shutdown(self._shutdown)

    def _poll_camera_frame(self, _evt):
        if self.cap is None:
            return
        ok, frame = self.cap.read()
        if ok and frame is not None:
            with self.frame_lock:
                self.latest_frame = frame

    def start_survey(self, boundary_coordinates, spacing=20.0, altitude=40):
        waypoint_list = self.generate_zigzag_waypoints(boundary_coordinates, altitude, spacing)
        if not waypoint_list:
            rospy.logerr("No waypoints generated. Aborting survey start.")
            return

        self.total_waypoints = len(waypoint_list)-1
        rospy.loginfo(f"Generated {self.total_waypoints} waypoints.")

        self.set_mode("GUIDED")
        self.create_waypoint(waypoint_list)
        rospy.loginfo("Survey mission uploaded. Switching to AUTO.")
        time.sleep(0.5)
        self.set_mode("AUTO")

    def load_boundary(self, filename):
        waypoints = []
        try:
            with open(filename, 'r') as file:
                for line in file:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        lat, lon = line.split(',')
                        waypoints.append([float(lat), float(lon)])
                    except ValueError:
                        rospy.logwarn(f"Skipping invalid line in boundary file: '{line}'")
        except FileNotFoundError:
            rospy.logerr(f"Boundary file not found: {filename}")
        return waypoints

    def set_mode(self, mode, timeout=5.0):
        try:
            rospy.wait_for_service('/mavros/set_mode', timeout=timeout)
            resp = self.set_mode_client(0, mode)
            rospy.loginfo(f"Set mode response: {resp.mode_sent if hasattr(resp,'mode_sent') else resp}")
        except (rospy.ROSException, rospy.ServiceException) as e:
            rospy.logerr(f"Failed to set mode to {mode}: {e}")

    def task_command_callback(self, msg):
        self.cmd = msg.data
        rospy.loginfo(f"Task command received: {self.cmd}")
        if self.cmd == "survey_and_detection":
            rospy.loginfo("survey and detection command received")
            self.boundary_coordinates = self.load_boundary("/home/raft/jakrif_ws/src/airdrop_area_survey/jaipur.txt")
            if not self.boundary_coordinates:
                rospy.logerr("No boundary coordinates loaded; aborting.")
                return
            self.start_survey(self.boundary_coordinates)

    def gps_callback(self, msg):
        self.prev_latitude = self.latest_latitude
        self.prev_longitude = self.latest_longitude

        self.latest_latitude = msg.latitude
        self.latest_longitude = msg.longitude
        self.latest_altitude = msg.altitude

        if self.prev_latitude is not None and self.prev_longitude is not None:
            if (self.prev_latitude != self.latest_latitude) or (self.prev_longitude != self.latest_longitude):
                self.last_direction_deg = self.calculate_initial_bearing(
                    (self.prev_latitude, self.prev_longitude),
                    (self.latest_latitude, self.latest_longitude)
                )

    def waypoint_reached_callback(self, msg):
        if self.cmd == "survey_and_detection":
            rospy.loginfo(f"Waypoint index {msg.wp_seq} reached. ({self.waypoints_reached+1}/{self.total_waypoints})")
            self.waypoints_reached += 1
            self.capture_and_save_image()

            if self.total_waypoints==self.waypoints_reached and self.total_waypoints!= 0 :
                # Generate code below this
                if not self.secondary_mission_started:
                    self.secondary_mission_started = True
                    rospy.loginfo("Primary survey complete. Preparing random zig-zag mission around geometric center.")

                    # 1) Clear current mission
                    cleared = self.waypoint_clear_client()
                    rospy.loginfo(f"Cleared existing waypoints (explicit call): {cleared}")

                    # 2) Compute geometric center from 4 rectangle corners
                    if not getattr(self, 'boundary_coordinates', None) or len(self.boundary_coordinates) < 4:
                        rospy.logerr("Insufficient boundary corners to compute geometric center. Ending task.")
                        self.complete_task()
                        return
                    corners = self.boundary_coordinates[:4]
                    center_lat, center_lon = self.compute_rectangle_geometric_center(corners)
                    rospy.loginfo(f"Geometric center: lat={center_lat:.8f}, lon={center_lon:.8f}")

                    # 3) Generate 40 random zig-zag waypoints within 10 meters of the center
                    mission_altitude = self.latest_altitude if self.latest_altitude is not None else 40.0
                    zigzag_waypoints = self.generate_random_zigzag_waypoints_around_center(
                        center=(center_lat, center_lon),
                        count=40,
                        radius_m=10.0,
                        altitude=mission_altitude,
                    )

                    # 4) Upload and start execution
                    self.set_mode("GUIDED")
                    self.create_waypoint(zigzag_waypoints)
                    self.total_waypoints = len(zigzag_waypoints) - 1
                    self.waypoints_reached = 0
                    rospy.loginfo("Random zig-zag mission uploaded. Switching to AUTO.")
                    time.sleep(0.5)
                    self.set_mode("AUTO")
                else:
                    # Second mission completed; finish task
                    rospy.loginfo("Secondary zig-zag mission complete.")
                    self.complete_task()

    def capture_and_save_image(self):
        with self.frame_lock:
            frame = None if self.latest_frame is None else self.latest_frame.copy()
        if frame is None:
            rospy.logwarn("No camera frame available; skipping capture.")
            return

        os.makedirs(SAVE_DIR, exist_ok=True)
        file_path = os.path.join(SAVE_DIR, f"frame{self.frame_counter:06d}.jpg")

        try:
            # Convert BGR (OpenCV) to RGB (Pillow) and save JPEG atomically
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            tmp_path = file_path + ".tmp"
            img.save(tmp_path, format="JPEG", quality=92, subsampling=0, optimize=True)
            os.replace(tmp_path, file_path)
        except Exception as e:
            rospy.logerr(f"Failed to write image: {file_path} ({e})")
            # Cleanup tmp file if present
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except Exception:
                pass
            return

        rospy.loginfo(f"Captured and saved image: {file_path}")

        if all(x is not None for x in [self.latest_latitude, self.latest_longitude, self.latest_altitude]):
            try:
                self.add_geotag_metadata(file_path)
            except Exception as e:
                rospy.logerr(f"Geotagging failed: {e}")
        else:
            rospy.logwarn("GPS data unavailable; skipping geotagging.")

        self.frame_counter += 1

    def add_geotag_metadata(self, image_path):
        def decimal_to_dms(decimal_degrees):
            dd = abs(decimal_degrees)
            degrees = int(dd)
            minutes_full = (dd - degrees) * 60
            minutes = int(minutes_full)
            seconds = round((minutes_full - minutes) * 60 * 100)
            return [(degrees, 1), (minutes, 1), (int(seconds), 100)]

        if self.latest_latitude is None or self.latest_longitude is None:
            raise ValueError("No GPS fix to write into EXIF")

        if self.prev_latitude is not None and self.prev_longitude is not None:
            direction_deg = self.calculate_initial_bearing(
                (self.prev_latitude, self.prev_longitude),
                (self.latest_latitude, self.latest_longitude)
            )
        else:
            direction_deg = float(self.last_direction_deg)

        self.last_direction_deg = direction_deg

        gps_ifd = {
            piexif.GPSIFD.GPSLatitudeRef: 'N' if self.latest_latitude >= 0 else 'S',
            piexif.GPSIFD.GPSLatitude: decimal_to_dms(self.latest_latitude),
            piexif.GPSIFD.GPSLongitudeRef: 'E' if self.latest_longitude >= 0 else 'W',
            piexif.GPSIFD.GPSLongitude: decimal_to_dms(self.latest_longitude),
            piexif.GPSIFD.GPSAltitudeRef: 0 if self.latest_altitude >= 0 else 1,
            piexif.GPSIFD.GPSAltitude: (int(abs(self.latest_altitude * 100)), 100),
            piexif.GPSIFD.GPSImgDirectionRef: 'T',
            piexif.GPSIFD.GPSImgDirection: (int(round(direction_deg * 100)), 100),
        }

        exif_dict = {"GPS": gps_ifd}
        exif_bytes = piexif.dump(exif_dict)
        piexif.insert(exif_bytes, image_path)
        rospy.loginfo(f"Geotag metadata added to {image_path} (direction {direction_deg:.2f}°)")

    def complete_task(self):
        rospy.loginfo("Survey completed, task finished.")
        self.task_command_pub.publish(True)

    def calculate_initial_bearing(self, point1, point2):
        lat1, lon1 = math.radians(point1[0]), math.radians(point1[1])
        lat2, lon2 = math.radians(point2[0]), math.radians(point2[1])
        d_lon = lon2 - lon1
        x = math.sin(d_lon) * math.cos(lat2)
        y = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(d_lon)
        return (math.degrees(math.atan2(x, y)) + 360) % 360

    def generate_zigzag_waypoints(self, boundary, altitude, spacing):
        def is_inside_rectangle(point, rect):
            def cross_product(p1, p2, p3):
                return (p2[0] - p1[0]) * (p3[1] - p1[1]) - (p2[1] - p1[1]) * (p3[0] - p1[0])
            return all(cross_product(rect[i], rect[(i + 1) % 4], point) >= 0 for i in range(4))

        long_side_bearing = self.calculate_initial_bearing(boundary[0], boundary[1])
        short_side_bearing = (long_side_bearing + 90) % 360

        waypoints = []
        current_row_start = boundary[0]
        direction = 1

        while True:
            current_row = []
            current_point = current_row_start

            while is_inside_rectangle(current_point, boundary):
                current_row.append((current_point[0], current_point[1], altitude))
                step = geodesic(meters=spacing).destination(Point(*current_point), long_side_bearing)
                current_point = (step.latitude, step.longitude)

            if direction == 1:
                waypoints.extend(current_row)
            else:
                waypoints.extend(reversed(current_row))
            direction *= -1

            step = geodesic(meters=spacing).destination(Point(*current_row_start), short_side_bearing)
            current_row_start = (step.latitude, step.longitude)

            if not is_inside_rectangle(current_row_start, boundary):
                break

        return waypoints

    def create_waypoint(self, waypoint_list):
        try:
            rospy.wait_for_service('/mavros/mission/clear', timeout=3.0)
            clear_srv = rospy.ServiceProxy('mavros/mission/clear', WaypointClear)
            cleared = clear_srv()
            rospy.loginfo("Cleared waypoints: %s", getattr(cleared, 'success', cleared))
        except (rospy.ROSException, rospy.ServiceException) as e:
            rospy.logwarn(f"Could not clear waypoints: {e}")

        waypoints = []
        for lat, lon, alt in waypoint_list:
            wp = Waypoint()
            wp.frame = 3
            wp.command = 16
            wp.is_current = False
            wp.autocontinue = True
            wp.param1 = 0
            wp.param2 = 0
            wp.param3 = 0
            wp.param4 = 0
            wp.x_lat = lat
            wp.y_long = lon
            wp.z_alt = alt
            waypoints.append(wp)

        try:
            rospy.wait_for_service('mavros/mission/push', timeout=5.0)
            push_srv = rospy.ServiceProxy('mavros/mission/push', WaypointPush)
            resp = push_srv(start_index=0, waypoints=waypoints)
            rospy.loginfo("Waypoint push success: %s", getattr(resp, 'success', resp))
            try:
                rospy.wait_for_service('/mavros/mission/pull', timeout=3.0)
                pull_srv = rospy.ServiceProxy('/mavros/mission/pull', WaypointPull)
                pull_resp = pull_srv()
                rospy.loginfo("Pulled waypoints: %s", getattr(pull_resp, 'wp_received', 'unknown'))
            except (rospy.ROSException, rospy.ServiceException) as e:
                rospy.logwarn(f"Could not pull mission after push: {e}")
        except (rospy.ROSException, rospy.ServiceException) as e:
            rospy.logerr(f"Service call failed during push: {e}")

    def waypoint_clear_client(self):
        try:
            rospy.wait_for_service('mavros/mission/clear', timeout=3.0)
            clear_srv = rospy.ServiceProxy('mavros/mission/clear', WaypointClear)
            return clear_srv().success
        except (rospy.ROSException, rospy.ServiceException) as e:
            rospy.logerr(f"Service call failed: {e}")
            return False

    # ---- New helper functions ----
    def compute_rectangle_geometric_center(self, corners):
        """
        Compute geometric center of a rectangle given its 4 corner coordinates.
        corners: list/tuple of 4 points [(lat, lon), ...]
        Returns (lat, lon)
        """
        if corners is None or len(corners) != 4:
            raise ValueError("Exactly 4 corner coordinates are required")
        avg_lat = sum(p[0] for p in corners) / 4.0
        avg_lon = sum(p[1] for p in corners) / 4.0
        return (avg_lat, avg_lon)

    def generate_random_zigzag_waypoints_around_center(self, center, count=40, radius_m=10.0, altitude=40.0):
        """
        Generate `count` random zig-zag waypoints around `center` within `radius_m`.
        Each waypoint is a (lat, lon, alt) tuple.
        Zig-zag effect achieved by alternating base bearings with small random jitter.
        """
        center_lat, center_lon = center
        waypoints = []
        base_bearings = [0, 180, 90, 270]  # alternate across axes to zig-zag around center
        for i in range(count):
            base = base_bearings[i % len(base_bearings)]
            jitter = random.uniform(-25.0, 25.0)
            bearing = (base + jitter) % 360.0
            distance_m = random.uniform(max(0.5, radius_m * 0.4), radius_m)
            dest = geodesic(meters=distance_m).destination(Point(center_lat, center_lon), bearing)
            waypoints.append((dest.latitude, dest.longitude, float(altitude)))
        return waypoints

    def _shutdown(self):
        rospy.loginfo("Shutting down: releasing camera and cleaning up.")
        try:
            if hasattr(self, "frame_timer") and self.frame_timer is not None:
                self.frame_timer.shutdown()
        except Exception:
            pass
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass


if __name__ == "__main__":
    try:
        survey = AirdropSurveyAndImageCapture()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
