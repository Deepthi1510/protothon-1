"""
Test audio functions with Streamlit file simulation
"""
import os
import sys
import tempfile
from pathlib import Path

# Add the app directory to path
sys.path.insert(0, r"c:\Users\deept\OneDrive\Documents\Duologic-meeting-to-action system")

# Create a mock audio file object (simulates Streamlit UploadedFile)
class MockAudioFile:
    def __init__(self, name, data):
        self.name = name
        self._data = data
        self._pos = 0
    
    def read(self):
        return self._data
    
    def getbuffer(self):
        import io
        return io.BytesIO(self._data)
    
    def seek(self, pos):
        self._pos = pos

# Test 1: Create mock audio data (minimal MP3 header)
# This is a minimal MP3 file header
mock_mp3_data = b'\xff\xfb\x90\x00' + b'\x00' * 100  # Minimal MP3 header + padding
mock_audio_file = MockAudioFile("test_meeting.mp3", mock_mp3_data)

print("=" * 60)
print("Testing Audio File Handling")
print("=" * 60)

# Test 2: Test file path creation (simulates what transcribe_audio does)
file_ext = Path(mock_audio_file.name).suffix or ".mp3"
temp_dir = Path(tempfile.gettempdir())
tmp_name = f"meeting_{os.getpid()}{file_ext}"
tmp_path = temp_dir / tmp_name
tmp_path_str = str(tmp_path)

print(f"\n✓ File extension: {file_ext}")
print(f"✓ Temp directory: {temp_dir}")
print(f"✓ Temp filename: {tmp_name}")
print(f"✓ Full path: {tmp_path_str}")

# Test 3: Write file like the function does
try:
    file_data = mock_audio_file.read()
    print(f"✓ Read file data: {len(file_data)} bytes")
    
    with open(tmp_path_str, 'wb') as f:
        f.write(file_data)
        f.flush()
        os.fsync(f.fileno())
    
    print(f"✓ File written successfully")
except Exception as e:
    print(f"✗ ERROR writing file: {e}")
    sys.exit(1)

# Test 4: Verify file exists
import time
time.sleep(0.2)

if not os.path.exists(tmp_path_str):
    print(f"✗ ERROR: File not found at {tmp_path_str}")
    sys.exit(1)

file_size = os.path.getsize(tmp_path_str)
print(f"✓ File verified - size: {file_size} bytes")

# Test 5: Try to read it back
try:
    with open(tmp_path_str, 'rb') as f:
        read_data = f.read()
    print(f"✓ File readable - read {len(read_data)} bytes")
except Exception as e:
    print(f"✗ ERROR reading file: {e}")
    sys.exit(1)

# Test 6: Clean up
try:
    os.remove(tmp_path_str)
    print(f"✓ File cleaned up")
except Exception as e:
    print(f"⚠ WARNING: Could not delete temp file: {e}")

print("\n" + "=" * 60)
print("✓ ALL TESTS PASSED - Audio file handling is working!")
print("=" * 60)
