from ultralytics import YOLO

# Load a pretrained model (recommended for training)
model = YOLO() 

# Train the model with a custom dataset
# Specify your dataset config file, number of epochs, image size, etc.
results = model.train(data="/media/system/ZERBUIS_EXT_STOR/dcf-ai/car_dataset/data.yaml", epochs=100, imgsz=640, batch=64, device= 'cuda:0')
