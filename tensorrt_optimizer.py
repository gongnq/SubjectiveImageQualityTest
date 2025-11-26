#!/usr/bin/env python3
"""
TensorRT Optimizer for ONNX Models - Optimized for Jetson Orin Nano
Supports FP32, FP16, and INT8 quantization
"""

import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import numpy as np
from PIL import Image
import time
import os
import glob

TRT_LOGGER = trt.Logger(trt.Logger.INFO)

class TensorRTInference:
    def __init__(self, engine_path):
        """
        Initialize TensorRT inference engine
        
        Args:
            engine_path: Path to TensorRT engine file
        """
        print(f"Loading TensorRT engine: {engine_path}")
        
        # Load engine
        with open(engine_path, 'rb') as f:
            engine_data = f.read()
        
        runtime = trt.Runtime(TRT_LOGGER)
        self.engine = runtime.deserialize_cuda_engine(engine_data)
        self.context = self.engine.create_execution_context()
        
        # Allocate memory
        self.inputs, self.outputs, self.bindings, self.stream = self._allocate_buffers()
        
        print(f"TensorRT engine loaded successfully")
        print(f"Max batch size: {self.engine.max_batch_size}")
    
    def _allocate_buffers(self):
        """Allocate GPU memory"""
        inputs = []
        outputs = []
        bindings = []
        stream = cuda.Stream()
        
        for binding in self.engine:
            size = trt.volume(self.engine.get_binding_shape(binding))
            dtype = trt.nptype(self.engine.get_binding_dtype(binding))
            
            # Allocate host and device memory
            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            
            bindings.append(int(device_mem))
            
            if self.engine.binding_is_input(binding):
                inputs.append({'host': host_mem, 'device': device_mem})
            else:
                outputs.append({'host': host_mem, 'device': device_mem})
        
        return inputs, outputs, bindings, stream
    
    def infer(self, input_data):
        """
        Execute inference
        
        Args:
            input_data: Input data as numpy array
            
        Returns:
            Output data
        """
        # Copy input data to GPU
        np.copyto(self.inputs[0]['host'], input_data.ravel())
        cuda.memcpy_htod_async(self.inputs[0]['device'], self.inputs[0]['host'], self.stream)
        
        # Run inference
        self.context.execute_async_v2(bindings=self.bindings, stream_handle=self.stream.handle)
        
        # Copy output data to CPU
        cuda.memcpy_dtoh_async(self.outputs[0]['host'], self.outputs[0]['device'], self.stream)
        self.stream.synchronize()
        
        return self.outputs[0]['host']

class Int8Calibrator(trt.IInt8EntropyCalibrator2):
    """INT8 Calibrator for quantization"""
    
    def __init__(self, calibration_images, cache_file='calibration.cache', batch_size=1):
        trt.IInt8EntropyCalibrator2.__init__(self)
        
        self.cache_file = cache_file
        self.batch_size = batch_size
        self.current_index = 0
        
        # Load calibration images
        print(f"Loading {len(calibration_images)} calibration images...")
        self.images = []
        for img_path in calibration_images:
            try:
                img = Image.open(img_path).convert('RGB')
                img = img.resize((600, 600))
                x = np.array(img).astype(np.float32) / 255.0
                x = np.transpose(x, (2, 0, 1))
                self.images.append(x)
            except Exception as e:
                print(f"Error loading {img_path}: {e}")
        
        self.images = np.array(self.images)
        print(f"Loaded {len(self.images)} images for calibration")
        
        # Allocate GPU memory
        self.device_input = cuda.mem_alloc(self.images[0].nbytes * batch_size)
    
    def get_batch_size(self):
        return self.batch_size
    
    def get_batch(self, names):
        if self.current_index + self.batch_size > len(self.images):
            return None
        
        batch = self.images[self.current_index:self.current_index + self.batch_size]
        cuda.memcpy_htod(self.device_input, batch)
        self.current_index += self.batch_size
        
        return [int(self.device_input)]
    
    def read_calibration_cache(self):
        # Check if cache file exists
        if os.path.exists(self.cache_file):
            with open(self.cache_file, "rb") as f:
                return f.read()
        return None
    
    def write_calibration_cache(self, cache):
        with open(self.cache_file, "wb") as f:
            f.write(cache)

def convert_onnx_to_tensorrt(onnx_path, engine_path, precision='fp16', 
                             max_batch_size=1, workspace_size=4,
                             calibration_images=None):
    """
    Convert ONNX model to TensorRT engine
    
    Args:
        onnx_path: Path to ONNX model
        engine_path: Output path for TensorRT engine
        precision: Precision mode ('fp32', 'fp16', 'int8')
        max_batch_size: Maximum batch size
        workspace_size: Workspace size in GB
        calibration_images: List of image paths for INT8 calibration
    """
    print(f"\n{'='*60}")
    print(f"Converting ONNX model to TensorRT")
    print(f"{'='*60}")
    print(f"Input: {onnx_path}")
    print(f"Output: {engine_path}")
    print(f"Precision: {precision.upper()}")
    print(f"Workspace: {workspace_size}GB")
    
    # Create builder and network
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, TRT_LOGGER)
    
    # Parse ONNX model
    print("\nParsing ONNX model...")
    with open(onnx_path, 'rb') as model:
        if not parser.parse(model.read()):
            print('ERROR: Failed to parse ONNX model')
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            return False
    
    print('ONNX model parsed successfully')
    
    # Configure builder
    config = builder.create_builder_config()
    config.max_workspace_size = workspace_size * (1 << 30)  # Convert GB to bytes
    
    # Set precision mode
    if precision == 'fp16':
        if builder.platform_has_fast_fp16:
            print('Enabling FP16 mode')
            config.set_flag(trt.BuilderFlag.FP16)
        else:
            print('WARNING: FP16 not supported on this platform, using FP32')
    
    elif precision == 'int8':
        if builder.platform_has_fast_int8:
            print('Enabling INT8 mode')
            config.set_flag(trt.BuilderFlag.INT8)
            
            if calibration_images:
                print(f'Using {len(calibration_images)} images for calibration')
                calibrator = Int8Calibrator(calibration_images, batch_size=max_batch_size)
                config.int8_calibrator = calibrator
            else:
                print('ERROR: INT8 mode requires calibration images')
                return False
        else:
            print('WARNING: INT8 not supported on this platform')
            return False
    
    # Build engine
    print('\nBuilding TensorRT engine...')
    print('This may take several minutes, please be patient...')
    
    start_time = time.time()
    engine = builder.build_engine(network, config)
    build_time = time.time() - start_time
    
    if engine is None:
        print('ERROR: Failed to build engine')
        return False
    
    print(f'Engine built successfully in {build_time:.2f} seconds')
    
    # Save engine
    with open(engine_path, 'wb') as f:
        f.write(engine.serialize())
    
    # Get engine size
    engine_size = os.path.getsize(engine_path) / (1024 * 1024)  # MB
    
    print(f'\n{'='*60}')
    print(f'TensorRT engine saved: {engine_path}')
    print(f'Engine size: {engine_size:.2f} MB')
    print(f'Build time: {build_time:.2f} seconds')
    print(f'{'='*60}\n')
    
    return True

def benchmark_tensorrt(engine_path, num_iterations=100, warmup_iterations=10):
    """
    Benchmark TensorRT engine performance
    
    Args:
        engine_path: Path to TensorRT engine
        num_iterations: Number of test iterations
        warmup_iterations: Number of warmup iterations
    """
    print(f"\n{'='*60}")
    print(f"Benchmarking TensorRT Engine")
    print(f"{'='*60}")
    
    # Load engine
    inference = TensorRTInference(engine_path)
    
    # Create random input data
    input_data = np.random.randn(1, 3, 600, 600).astype(np.float32)
    
    # Warmup
    print(f"\nWarming up ({warmup_iterations} iterations)...")
    for _ in range(warmup_iterations):
        inference.infer(input_data)
        inference.stream.synchronize()
    
    # Benchmark
    print(f"Running benchmark ({num_iterations} iterations)...")
    times = []
    for i in range(num_iterations):
        start_time = time.time()
        inference.infer(input_data)
        inference.stream.synchronize()
        elapsed = time.time() - start_time
        times.append(elapsed)
        
        if (i + 1) % 20 == 0:
            print(f"Progress: {i + 1}/{num_iterations}")
    
    # Calculate statistics
    times = np.array(times)
    
    print(f"\n{'='*60}")
    print(f"Benchmark Results:")
    print(f"{'='*60}")
    print(f"Iterations: {num_iterations}")
    print(f"Average inference time: {np.mean(times)*1000:.2f} ms")
    print(f"Minimum inference time: {np.min(times)*1000:.2f} ms")
    print(f"Maximum inference time: {np.max(times)*1000:.2f} ms")
    print(f"Standard deviation: {np.std(times)*1000:.2f} ms")
    print(f"Median: {np.median(times)*1000:.2f} ms")
    print(f"95th percentile: {np.percentile(times, 95)*1000:.2f} ms")
    print(f"99th percentile: {np.percentile(times, 99)*1000:.2f} ms")
    print(f"Average FPS: {1.0/np.mean(times):.2f}")
    print(f"{'='*60}\n")

def compare_models(onnx_path, engines):
    """
    Compare performance of ONNX and different TensorRT engines
    
    Args:
        onnx_path: Path to ONNX model
        engines: List of TensorRT engine paths
    """
    print(f"\n{'='*60}")
    print(f"Model Performance Comparison")
    print(f"{'='*60}\n")
    
    results = []
    
    # Test ONNX Runtime
    try:
        import onnxruntime as ort
        print("Testing ONNX Runtime...")
        
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        session = ort.InferenceSession(onnx_path, providers=providers)
        
        input_name = session.get_inputs()[0].name
        output_name = session.get_outputs()[0].name
        
        # Create test data
        input_data = np.random.randn(1, 3, 600, 600).astype(np.float32)
        
        # Warmup
        for _ in range(10):
            session.run([output_name], {input_name: input_data})
        
        # Benchmark
        times = []
        for _ in range(100):
            start_time = time.time()
            session.run([output_name], {input_name: input_data})
            times.append(time.time() - start_time)
        
        avg_time = np.mean(times) * 1000
        fps = 1.0 / np.mean(times)
        
        results.append(('ONNX Runtime', avg_time, fps))
        print(f"  Average: {avg_time:.2f} ms, FPS: {fps:.2f}\n")
        
    except Exception as e:
        print(f"  Error testing ONNX Runtime: {e}\n")
    
    # Test TensorRT engines
    for engine_path in engines:
        if not os.path.exists(engine_path):
            print(f"Engine not found: {engine_path}")
            continue
        
        try:
            precision = 'FP16' if 'fp16' in engine_path else 'INT8' if 'int8' in engine_path else 'FP32'
            print(f"Testing TensorRT {precision}...")
            
            inference = TensorRTInference(engine_path)
            input_data = np.random.randn(1, 3, 600, 600).astype(np.float32)
            
            # Warmup
            for _ in range(10):
                inference.infer(input_data)
                inference.stream.synchronize()
            
            # Benchmark
            times = []
            for _ in range(100):
                start_time = time.time()
                inference.infer(input_data)
                inference.stream.synchronize()
                times.append(time.time() - start_time)
            
            avg_time = np.mean(times) * 1000
            fps = 1.0 / np.mean(times)
            
            results.append((f'TensorRT {precision}', avg_time, fps))
            print(f"  Average: {avg_time:.2f} ms, FPS: {fps:.2f}\n")
            
        except Exception as e:
            print(f"  Error testing {engine_path}: {e}\n")
    
    # Print comparison table
    if results:
        print(f"{'='*60}")
        print(f"{'Model':<20} {'Avg Time (ms)':<15} {'FPS':<10} {'Speedup':>10}")
        print(f"{'-'*60}")
        
        baseline = results[0][1]  # ONNX Runtime time
        for name, avg_time, fps in results:
            speedup = baseline / avg_time
            print(f"{name:<20} {avg_time:<15.2f} {fps:<10.2f} {speedup:>10.2f}x")
        
        print(f"{'='*60}\n")

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='TensorRT Model Converter and Optimizer for Jetson Orin Nano')
    parser.add_argument('--convert', action='store_true',
                       help='Convert ONNX model to TensorRT')
    parser.add_argument('--benchmark', action='store_true',
                       help='Benchmark TensorRT engine performance')
    parser.add_argument('--compare', action='store_true',
                       help='Compare ONNX and TensorRT performance')
    parser.add_argument('--onnx', default='efficientnet_b7_backyard_feeder_birds.onnx',
                       help='Path to ONNX model')
    parser.add_argument('--engine', default='bird_classifier_fp16.trt',
                       help='Path to TensorRT engine')
    parser.add_argument('--precision', choices=['fp32', 'fp16', 'int8'], default='fp16',
                       help='Precision mode (fp32, fp16, int8)')
    parser.add_argument('--workspace', type=int, default=4,
                       help='Workspace size in GB')
    parser.add_argument('--iterations', type=int, default=100,
                       help='Number of benchmark iterations')
    parser.add_argument('--calibration-images', type=str,
                       help='Path to calibration images for INT8 (e.g., /path/to/images/*.jpg)')
    
    args = parser.parse_args()
    
    if args.convert:
        calibration_images = None
        if args.precision == 'int8':
            if args.calibration_images:
                calibration_images = glob.glob(args.calibration_images)
                if not calibration_images:
                    print(f"ERROR: No calibration images found at {args.calibration_images}")
                    return
            else:
                print("ERROR: INT8 quantization requires --calibration-images argument")
                print("Example: --calibration-images /path/to/images/*.jpg")
                return
        
        convert_onnx_to_tensorrt(
            args.onnx, 
            args.engine,
            precision=args.precision,
            workspace_size=args.workspace,
            calibration_images=calibration_images
        )
    
    if args.benchmark:
        if not os.path.exists(args.engine):
            print(f"ERROR: Engine file not found: {args.engine}")
            return
        benchmark_tensorrt(args.engine, num_iterations=args.iterations)
    
    if args.compare:
        engines = [
            'bird_classifier_fp32.trt',
            'bird_classifier_fp16.trt',
            'bird_classifier_int8.trt'
        ]
        compare_models(args.onnx, engines)
    
    if not args.convert and not args.benchmark and not args.compare:
        print("Please specify at least one action:")
        print("  --convert    : Convert ONNX to TensorRT")
        print("  --benchmark  : Benchmark TensorRT engine")
        print("  --compare    : Compare all models")
        print("\nExamples:")
        print("  # Convert to FP16 (recommended for Orin Nano)")
        print("  python3 tensorrt_optimizer_orin.py --convert --precision fp16")
        print("\n  # Convert to INT8 with calibration")
        print("  python3 tensorrt_optimizer_orin.py --convert --precision int8 \\")
        print("    --calibration-images /path/to/bird/images/*.jpg")
        print("\n  # Benchmark")
        print("  python3 tensorrt_optimizer_orin.py --benchmark --engine bird_classifier_fp16.trt")
        print("\n  # Compare all models")
        print("  python3 tensorrt_optimizer_orin.py --compare")

if __name__ == "__main__":
    main()