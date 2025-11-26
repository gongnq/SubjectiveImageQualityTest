#!/usr/bin/env python3
"""
System Check Script for Jetson Orin Nano Bird Classification System
Verifies hardware, software, and configuration
"""

import sys
import platform
import subprocess

def print_header(title):
    """Print formatted header"""
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

def check_python_version():
    """Check Python version"""
    print_header("Checking Python Version")
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major >= 3 and version.minor >= 6:
        print("✓ Python version OK (>= 3.6)")
        return True
    else:
        print("✗ Python version too old, need >= 3.6")
        return False

def check_packages():
    """Check required Python packages"""
    print_header("Checking Required Python Packages")
    
    packages = {
        'numpy': 'numpy',
        'PIL': 'Pillow',
        'cv2': 'opencv-python',
        'onnxruntime': 'onnxruntime'
    }
    
    results = {}
    
    for module_name, package_name in packages.items():
        try:
            module = __import__(module_name)
            version = getattr(module, '__version__', 'unknown')
            print(f"✓ {package_name}: {version}")
            results[package_name] = True
        except ImportError:
            print(f"✗ {package_name}: Not installed")
            results[package_name] = False
    
    return all(results.values())

def check_onnxruntime_providers():
    """Check ONNX Runtime execution providers"""
    print_header("Checking ONNX Runtime Execution Providers")
    
    try:
        import onnxruntime as ort
        providers = ort.get_available_providers()
        
        print(f"Available providers: {', '.join(providers)}")
        
        if 'CUDAExecutionProvider' in providers:
            print("✓ CUDA acceleration available")
            cuda_available = True
        else:
            print("✗ CUDA acceleration not available, will use CPU")
            cuda_available = False
        
        return cuda_available
    except ImportError:
        print("✗ ONNX Runtime not installed")
        return False

def check_tensorrt():
    """Check TensorRT availability"""
    print_header("Checking TensorRT")
    
    try:
        import tensorrt as trt
        print(f"✓ TensorRT version: {trt.__version__}")
        
        # Check available features
        builder = trt.Builder(trt.Logger(trt.Logger.WARNING))
        
        if builder.platform_has_fast_fp16:
            print("✓ FP16 optimization supported")
        else:
            print("⚠ FP16 optimization not supported")
        
        if builder.platform_has_fast_int8:
            print("✓ INT8 quantization supported")
        else:
            print("⚠ INT8 quantization not supported")
        
        return True
    except ImportError:
        print("✗ TensorRT not installed or not available")
        print("  Note: TensorRT is usually installed with JetPack")
        return False
    except Exception as e:
        print(f"⚠ TensorRT check failed: {e}")
        return False

def check_camera():
    """Check camera availability"""
    print_header("Checking Camera")
    
    try:
        import cv2
        
        # Try to open camera 0
        cap = cv2.VideoCapture(0)
        
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                print(f"✓ Camera available, resolution: {frame.shape[1]}x{frame.shape[0]}")
                cap.release()
                return True
            else:
                print("✗ Camera opened but cannot read frames")
                cap.release()
                return False
        else:
            print("✗ Cannot open camera")
            print("  Note: Check camera connection and permissions")
            return False
    except Exception as e:
        print(f"✗ Error checking camera: {e}")
        return False

def check_cuda():
    """Check CUDA installation"""
    print_header("Checking CUDA")
    
    try:
        result = subprocess.run(['nvcc', '--version'], 
                              capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            for line in result.stdout.split('\n'):
                if 'release' in line.lower():
                    print(f"✓ CUDA installed: {line.strip()}")
                    return True
        else:
            print("✗ nvcc command failed")
            return False
    except FileNotFoundError:
        print("✗ CUDA not found (nvcc not in PATH)")
        return False
    except Exception as e:
        print(f"⚠ Error checking CUDA: {e}")
        return False

def check_jetson_info():
    """Check Jetson device information"""
    print_header("Jetson Device Information")
    
    try:
        # Check Jetson release
        with open('/etc/nv_tegra_release', 'r') as f:
            jetson_info = f.read().strip()
            print(f"Jetson release: {jetson_info}")
        
        # Check model
        result = subprocess.run(['cat', '/proc/device-tree/model'], 
                              capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            model = result.stdout.strip().replace('\x00', '')
            print(f"Device model: {model}")
            
            if 'Orin Nano' in model:
                print("✓ Detected Jetson Orin Nano")
                return True
            else:
                print(f"⚠ Not an Orin Nano (detected: {model})")
                return False
        
    except Exception as e:
        print(f"⚠ Cannot read Jetson information: {e}")
        return False

def check_power_mode():
    """Check current power mode"""
    print_header("Checking Power Mode")
    
    try:
        result = subprocess.run(['nvpmodel', '-q'], 
                              capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            print(result.stdout.strip())
            
            if 'MAXN' in result.stdout or 'MODE_15W' in result.stdout:
                print("✓ Running in high performance mode")
            else:
                print("⚠ Not in maximum performance mode")
                print("  Tip: Use 'sudo nvpmodel -m 0' for maximum performance")
            
            return True
    except Exception as e:
        print(f"⚠ Cannot check power mode: {e}")
        return False

def check_model_files():
    """Check if model files exist"""
    print_header("Checking Model Files")
    
    import os
    
    files = {
        'efficientnet_b7_backyard_feeder_birds.onnx': 'ONNX model (required)',
        'labels.txt': 'Labels file (optional)',
        'bird_classifier_fp16.trt': 'TensorRT FP16 engine (optional)',
        'bird_classifier_int8.trt': 'TensorRT INT8 engine (optional)'
    }
    
    results = {}
    
    for filename, description in files.items():
        if os.path.exists(filename):
            size = os.path.getsize(filename) / (1024 * 1024)  # MB
            print(f"✓ {filename} ({description}): {size:.2f} MB")
            results[filename] = True
        else:
            print(f"✗ {filename} ({description}): Not found")
            results[filename] = False
    
    return results

def check_memory():
    """Check available memory"""
    print_header("Checking Memory")
    
    try:
        with open('/proc/meminfo', 'r') as f:
            lines = f.readlines()
            
        mem_total = None
        mem_available = None
        swap_total = None
        
        for line in lines:
            if 'MemTotal' in line:
                mem_total = int(line.split()[1]) / 1024  # MB
            elif 'MemAvailable' in line:
                mem_available = int(line.split()[1]) / 1024  # MB
            elif 'SwapTotal' in line:
                swap_total = int(line.split()[1]) / 1024  # MB
        
        if mem_total:
            print(f"Total RAM: {mem_total:.0f} MB")
        if mem_available:
            print(f"Available RAM: {mem_available:.0f} MB")
            if mem_available < 1000:
                print("⚠ Low available memory (< 1GB)")
            else:
                print("✓ Sufficient available memory")
        
        if swap_total:
            print(f"Swap space: {swap_total:.0f} MB")
            if swap_total < 4096:
                print("⚠ Consider adding more swap space for TensorRT compilation")
        
        return True
        
    except Exception as e:
        print(f"⚠ Cannot read memory information: {e}")
        return False

def check_disk_space():
    """Check available disk space"""
    print_header("Checking Disk Space")
    
    try:
        import shutil
        total, used, free = shutil.disk_usage("/")
        
        print(f"Total: {total // (2**30)} GB")
        print(f"Used: {used // (2**30)} GB")
        print(f"Free: {free // (2**30)} GB")
        
        if free < 5 * (2**30):  # Less than 5GB
            print("⚠ Low disk space (< 5GB free)")
            return False
        else:
            print("✓ Sufficient disk space")
            return True
            
    except Exception as e:
        print(f"⚠ Cannot check disk space: {e}")
        return False

def print_recommendations():
    """Print recommendations based on check results"""
    print_header("Recommendations")
    
    print("\n🚀 Performance Optimization Tips:")
    print("1. Set maximum power mode:")
    print("   sudo nvpmodel -m 0")
    print("   sudo jetson_clocks")
    
    print("\n2. For best inference performance, convert to TensorRT:")
    print("   python3 tensorrt_optimizer_orin.py --convert --precision fp16")
    
    print("\n3. Monitor system during inference:")
    print("   sudo tegrastats")
    
    print("\n4. If memory is tight, add swap space:")
    print("   sudo fallocate -l 4G /swapfile")
    print("   sudo chmod 600 /swapfile")
    print("   sudo mkswap /swapfile")
    print("   sudo swapon /swapfile")
    
    print("\n5. Expected performance on Orin Nano 8GB:")
    print("   - ONNX Runtime (CUDA): ~150-200ms, 5-7 FPS")
    print("   - TensorRT FP16: ~40-60ms, 16-25 FPS")
    print("   - TensorRT INT8: ~25-35ms, 28-40 FPS")

def main():
    print("=" * 60)
    print("Bird Classification System - Environment Check")
    print("Jetson Orin Nano 8GB")
    print("=" * 60)
    
    # System information
    print_header("System Information")
    print(f"OS: {platform.system()} {platform.release()}")
    print(f"Architecture: {platform.machine()}")
    print(f"Processor: {platform.processor()}")
    
    # Run all checks
    checks = {
        'Jetson Device': check_jetson_info(),
        'Python Version': check_python_version(),
        'Python Packages': check_packages(),
        'ONNX Runtime': check_onnxruntime_providers(),
        'CUDA': check_cuda(),
        'TensorRT': check_tensorrt(),
        'Camera': check_camera(),
        'Power Mode': check_power_mode(),
        'Memory': check_memory(),
        'Disk Space': check_disk_space()
    }
    
    model_files = check_model_files()
    
    # Summary
    print_header("Check Summary")
    
    passed = sum(checks.values())
    total = len(checks)
    
    for check_name, result in checks.items():
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{check_name:<20} {status}")
    
    print(f"\nOverall: {passed}/{total} checks passed")
    
    # Status assessment
    print_header("System Status")
    
    if checks['Python Version'] and checks['Python Packages']:
        print("✓ Core environment is ready")
    else:
        print("✗ Core environment has issues")
        print("  Install dependencies: pip3 install -r requirements.txt")
    
    if checks['ONNX Runtime']:
        print("✓ CUDA acceleration available for ONNX Runtime")
    else:
        print("⚠ No CUDA acceleration, inference will be slower")
        print("  Install: pip3 install onnxruntime-gpu")
    
    if checks['TensorRT']:
        print("✓ TensorRT available for optimal performance")
    else:
        print("⚠ TensorRT not available")
        print("  Make sure JetPack is properly installed")
    
    if checks['Camera']:
        print("✓ Camera ready for real-time detection")
    else:
        print("⚠ No camera detected")
        print("  Check connection or use image inference mode")
    
    if model_files.get('efficientnet_b7_backyard_feeder_birds.onnx'):
        print("✓ ONNX model file ready")
    else:
        print("✗ ONNX model file missing")
        print("  Download: wget https://huggingface.co/n2b8/backyard-birds/resolve/main/efficientnet_b7_backyard_feeder_birds.onnx")
    
    # Next steps
    print_header("Next Steps")
    
    if not checks['Python Packages']:
        print("1. Install dependencies:")
        print("   pip3 install -r requirements.txt")
    
    if not model_files.get('efficientnet_b7_backyard_feeder_birds.onnx'):
        print("2. Download ONNX model")
    
    if checks['Python Version'] and checks['Python Packages'] and model_files.get('efficientnet_b7_backyard_feeder_birds.onnx'):
        print("\n✓ System is ready! You can start using:")
        print("  - Image inference: python3 bird_classifier_orin.py bird.jpg")
        print("  - Real-time detection: python3 bird_detector_realtime_orin.py")
        if checks['TensorRT']:
            print("  - TensorRT optimization: python3 tensorrt_optimizer_orin.py --convert --precision fp16")
    
    # Print recommendations
    print_recommendations()
    
    print("\n" + "=" * 60)
    print("Check complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()