#!/usr/bin/env python3
"""
Bird Classification Inference Script for Jetson Orin Nano
Supports single image inference with top-k predictions
"""

import onnxruntime as ort
import numpy as np
from PIL import Image
import sys
import time

class BirdClassifier:
    def __init__(self, model_path="efficientnet_b7_backyard_feeder_birds.onnx", labels_path=None):
        """
        Initialize Bird Classifier
        
        Args:
            model_path: Path to ONNX model file
            labels_path: Path to labels file (optional)
        """
        print(f"Loading model: {model_path}")
        
        # Set ONNX Runtime to use CUDA for Orin Nano
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        self.session = ort.InferenceSession(model_path, providers=providers)
        
        # Print active execution providers
        print(f"Active providers: {self.session.get_providers()}")
        
        # Get input/output information
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        
        print(f"Input node: {self.input_name}")
        print(f"Output node: {self.output_name}")
        
        # Load labels
        self.labels = self._load_labels(labels_path)
        
        print("Model loaded successfully!")
    
    def _load_labels(self, labels_path):
        """Load labels from file"""
        if labels_path:
            try:
                with open(labels_path, 'r') as f:
                    return [line.strip() for line in f.readlines()]
            except Exception as e:
                print(f"Cannot load labels file: {e}")
        return None
    
    def preprocess(self, image_path):
        """
        Preprocess image for inference
        
        Args:
            image_path: Path to image file
            
        Returns:
            Preprocessed image array
        """
        # Open and resize image
        img = Image.open(image_path).convert('RGB')
        img = img.resize((600, 600))
        
        # Convert to numpy array and normalize to [0, 1]
        x = np.array(img).astype(np.float32) / 255.0
        
        # Convert to CHW format and add batch dimension
        x = np.transpose(x, (2, 0, 1))[np.newaxis, :]
        
        return x
    
    def predict(self, image_path, top_k=5):
        """
        Run inference on image
        
        Args:
            image_path: Path to image file
            top_k: Number of top predictions to return
            
        Returns:
            Predicted class index, confidence, and top-k predictions
        """
        # Preprocess
        start_time = time.time()
        x = self.preprocess(image_path)
        preprocess_time = time.time() - start_time
        
        # Inference
        start_time = time.time()
        outputs = self.session.run([self.output_name], {self.input_name: x})
        inference_time = time.time() - start_time
        
        # Get prediction results
        pred_probs = outputs[0][0]
        pred_idx = np.argmax(pred_probs)
        confidence = pred_probs[pred_idx]
        
        # Get top-k predictions
        topk_indices = np.argsort(pred_probs)[-top_k:][::-1]
        topk_probs = pred_probs[topk_indices]
        
        print(f"\nPreprocessing time: {preprocess_time*1000:.2f} ms")
        print(f"Inference time: {inference_time*1000:.2f} ms")
        print(f"Total time: {(preprocess_time + inference_time)*1000:.2f} ms")
        
        return pred_idx, confidence, topk_indices, topk_probs
    
    def predict_and_display(self, image_path, top_k=5):
        """Predict and display results"""
        print(f"\nAnalyzing image: {image_path}")
        print("=" * 60)
        
        pred_idx, confidence, topk_indices, topk_probs = self.predict(image_path, top_k)
        
        print(f"\nPrediction result:")
        print(f"Class index: {pred_idx}")
        print(f"Confidence: {confidence:.4f} ({confidence*100:.2f}%)")
        
        if self.labels and pred_idx < len(self.labels):
            print(f"Bird species: {self.labels[pred_idx]}")
        
        print(f"\nTop-{top_k} predictions:")
        for i, (idx, prob) in enumerate(zip(topk_indices, topk_probs), 1):
            label = self.labels[idx] if self.labels and idx < len(self.labels) else f"Class {idx}"
            print(f"{i}. {label}: {prob:.4f} ({prob*100:.2f}%)")
        
        print("=" * 60)

def main():
    if len(sys.argv) < 2:
        print("Usage: python3 bird_classifier.py <image_path> [model_path] [labels_path]")
        print("Example: python3 bird_classifier.py bird.jpg")
        print("Example: python3 bird_classifier.py bird.jpg model.onnx labels.txt")
        sys.exit(1)
    
    image_path = sys.argv[1]
    model_path = sys.argv[2] if len(sys.argv) > 2 else "efficientnet_b7_backyard_feeder_birds.onnx"
    labels_path = sys.argv[3] if len(sys.argv) > 3 else "labels.txt"
    
    # Create classifier
    classifier = BirdClassifier(model_path, labels_path)
    
    # Run inference
    classifier.predict_and_display(image_path)

if __name__ == "__main__":
    main()