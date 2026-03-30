import urllib.request
import bz2
import os

print("Downloading shape predictor model...")
url = "https://github.com/davisking/dlib-models/raw/master/shape_predictor_68_face_landmarks.dat.bz2"

# Download the compressed file
temp_file = "shape_predictor_68_face_landmarks.dat.bz2"
urllib.request.urlretrieve(url, temp_file)

print("Extracting the model...")
with bz2.BZ2File(temp_file, 'rb') as source, open("shape_predictor_68_face_landmarks.dat", 'wb') as dest:
    dest.write(source.read())

# Clean up the compressed file
os.remove(temp_file)

print("Model downloaded and extracted successfully!")
