"""
System Check Script

Verifies that all components are properly installed and configured
before starting training.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def check_python_version():
    """Check Python version."""
    logger.info("Checking Python version...")
    version = sys.version_info
    if version.major >= 3 and version.minor >= 10:
        logger.info(f"  ✓ Python {version.major}.{version.minor}.{version.micro}")
        return True
    else:
        logger.error(f"  ✗ Python {version.major}.{version.minor}.{version.micro} (need 3.10+)")
        return False


def check_dependencies():
    """Check required packages."""
    logger.info("Checking dependencies...")
    
    required = {
        "torch": "PyTorch",
        "numpy": "NumPy",
        "requests": "Requests",
        "yaml": "PyYAML",
        "tqdm": "tqdm"
    }
    
    all_installed = True
    for module, name in required.items():
        try:
            __import__(module)
            logger.info(f"  ✓ {name}")
        except ImportError:
            logger.error(f"  ✗ {name} - run: pip install {module}")
            all_installed = False
    
    return all_installed


def check_lm_studio():
    """Check LM Studio connection."""
    logger.info("Checking LM Studio connection...")

    try:
        from lm_studio_client import LMStudioClient, CompletionRequest

        client = LMStudioClient()
        request = CompletionRequest(prompt="Test", temperature=0.1, max_tokens=10)
        response = client.complete(request)

        logger.info(f"  ✓ Connected to LM Studio")
        logger.info(f"  ✓ Model responded: {response.text[:50]}...")
        return True
        
    except ConnectionError as e:
        logger.error(f"  ✗ Cannot connect to LM Studio")
        logger.error(f"    Make sure LM Studio is running with Qwen3-4B loaded")
        return False
    except Exception as e:
        logger.error(f"  ✗ Error: {e}")
        return False


def check_config():
    """Check configuration file."""
    logger.info("Checking configuration...")
    
    config_path = Path(__file__).parent / "config" / "config.yaml"
    
    if not config_path.exists():
        logger.error(f"  ✗ Config file not found: {config_path}")
        return False
    
    try:
        from utils import load_config
        config = load_config(str(config_path))
        logger.info(f"  ✓ Configuration loaded")
        
        # Check key sections
        required_sections = ["lm_studio", "stage1", "data_generation", "experiment"]
        for section in required_sections:
            if section in config:
                logger.info(f"    ✓ {section} section present")
            else:
                logger.warning(f"    ⚠ {section} section missing")
        
        return True
        
    except Exception as e:
        logger.error(f"  ✗ Error loading config: {e}")
        return False


def check_directories():
    """Check required directories."""
    logger.info("Checking directory structure...")
    
    base_dir = Path(__file__).parent
    required_dirs = [
        "src",
        "experiments",
        "config",
        "data",
        "data/synthetic",
        "logs",
        "models"
    ]
    
    all_exist = True
    for dir_path in required_dirs:
        full_path = base_dir / dir_path
        if full_path.exists():
            logger.info(f"  ✓ {dir_path}/")
        else:
            logger.warning(f"  ⚠ {dir_path}/ - will be created automatically")
            full_path.mkdir(parents=True, exist_ok=True)
            logger.info(f"    Created {dir_path}/")
    
    return all_exist


def check_torch_device():
    """Check PyTorch device availability."""
    logger.info("Checking PyTorch device...")
    
    try:
        import torch
        
        if torch.cuda.is_available():
            logger.info(f"  ✓ CUDA available: {torch.cuda.get_device_name(0)}")
            logger.info(f"    Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB")
        elif torch.backends.mps.is_available():
            logger.info(f"  ✓ Apple Silicon (MPS) available")
        else:
            logger.info(f"  ⚠ Using CPU (training will be slower)")
        
        return True
        
    except Exception as e:
        logger.error(f"  ✗ Error checking device: {e}")
        return False


def main():
    """Run all system checks."""
    print("\n" + "="*70)
    print("SELF-LEARNING BOOTSTRAP SYSTEM CHECK")
    print("="*70 + "\n")
    
    checks = [
        ("Python Version", check_python_version),
        ("Dependencies", check_dependencies),
        ("Directory Structure", check_directories),
        ("Configuration", check_config),
        ("PyTorch Device", check_torch_device),
        ("LM Studio Connection", check_lm_studio),
    ]
    
    results = []
    
    for name, check_func in checks:
        try:
            result = check_func()
            results.append((name, result))
        except Exception as e:
            logger.error(f"Error in {name} check: {e}")
            results.append((name, False))
        print()  # Blank line between checks
    
    # Summary
    print("="*70)
    print("SUMMARY")
    print("="*70)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status:<10} {name}")
    
    print("="*70)
    print(f"\nPassed: {passed}/{total}")
    
    if passed == total:
        print("\n✓ All checks passed! System is ready for training.")
        print("\nNext steps:")
        print("  1. python experiments/generate_episodes.py --num-episodes 100")
        print("  2. python experiments/stage1_training.py")
    else:
        print("\n✗ Some checks failed. Please fix the issues above before training.")
        print("\nSee QUICKSTART.md for troubleshooting help.")
    
    print("="*70 + "\n")
    
    return passed == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
