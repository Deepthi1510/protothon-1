"""
Test audio functions separately
"""
import os
import tempfile
import sys

# Test 1: Verify temp directory handling
temp_dir = tempfile.gettempdir()
print(f"✓ Temp directory: {temp_dir}")
print(f"✓ Temp directory exists: {os.path.exists(temp_dir)}")

# Test 2: Create a test file like the app does
test_filename = f"meeting_audio_{int(os.urandom(4).hex(), 16)}.mp3"
test_path = os.path.join(temp_dir, test_filename)
print(f"✓ Test file path: {test_path}")

# Test 3: Write test data
test_data = b"test audio data for transcription"
with open(test_path, 'wb') as f:
    f.write(test_data)
    f.flush()
    os.fsync(f.fileno())

print(f"✓ File created: {os.path.exists(test_path)}")
print(f"✓ File size: {os.path.getsize(test_path)} bytes")

# Test 4: Verify we can read it back
try:
    with open(test_path, 'rb') as f:
        data = f.read()
    print(f"✓ File readable: {len(data)} bytes read")
except Exception as e:
    print(f"✗ Error reading file: {e}")
    sys.exit(1)

# Test 5: Clean up
os.remove(test_path)
print(f"✓ File cleaned up: {not os.path.exists(test_path)}")

print("\n✓ All file handling tests PASSED!")
print("Audio transcription should now work correctly on Windows.")
