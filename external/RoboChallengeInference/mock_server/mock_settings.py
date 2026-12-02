import os

REALSENSE_DEVICE_IDS = None
ROBOT_TAG = os.environ.get("ROBOCHALLENGE_MOCK_ROBOT_TAG", "aloha")
RECORD_DATA_DIR = os.environ.get(
    "ROBOCHALLENGE_MOCK_RECORD_DATA_DIR",
    "../20250919/pour_fries_into_plate/data/episode_001533",
)
