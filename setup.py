#!/usr/bin/env python3
"""
RAG Pipeline Setup & Validation Script
Run this after cloning the repository to set up your environment
Use --validate flag to check system status
"""

import os
import sys
import subprocess
import platform
import argparse
from pathlib import Path

def print_header(text):
    """Print a formatted header"""
    print("\n" + "="*60)
    print(f"  {text}")
    print("="*60 + "\n")

def print_step(step_num, total_steps, description):
    """Print step progress"""
    print(f"\n[{step_num}/{total_steps}] {description}")
    print("-" * 60)

def check_python_version():
    """Check if Python version is compatible"""
    version = sys.version_info
    if version.major == 3 and version.minor >= 8:
        print(f"✅ Python {version.major}.{version.minor}.{version.micro} detected")
        return True
    else:
        print(f"❌ Python 3.8+ required. You have {version.major}.{version.minor}.{version.micro}")
        return False

def install_python_packages():
    """Install required Python packages"""
    print("Installing Python dependencies...")
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade", "pip"], 
                      check=True, capture_output=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], 
                      check=True)
        print("✅ Python packages installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install packages: {e}")
        return False

def create_env_file():
    """Create .env file from template"""
    env_file = Path(".env")
    env_example = Path(".env.example")
    
    if env_file.exists():
        response = input("\n.env file already exists. Overwrite? (y/N): ").strip().lower()
        if response != 'y':
            print("⏭️  Keeping existing .env file")
            return True
    
    if env_example.exists():
        env_example.read_text()
        with open(env_example, 'r') as src, open(env_file, 'w') as dst:
            dst.write(src.read())
        print("✅ Created .env file from template")
        return True
    else:
        print("⚠️  .env.example not found")
        return False

def detect_tesseract():
    """Try to detect Tesseract installation"""
    common_paths = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",  # Windows
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        "/usr/bin/tesseract",  # Linux
        "/usr/local/bin/tesseract",  # macOS
        "/opt/homebrew/bin/tesseract",  # macOS M1
    ]
    
    # Try command first
    try:
        result = subprocess.run(['tesseract', '--version'], 
                              capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            print(f"✅ Tesseract found in PATH")
            return "tesseract"
    except:
        pass
    
    # Try common paths
    for path in common_paths:
        if Path(path).exists():
            print(f"✅ Tesseract found at: {path}")
            return path
    
    return None

def update_env_with_tesseract(tesseract_path):
    """Update .env file with Tesseract path"""
    env_file = Path(".env")
    if not env_file.exists():
        return False
    
    content = env_file.read_text()
    
    # Update or add TESSERACT_PATH
    if "TESSERACT_PATH=" in content:
        lines = content.split('\n')
        for i, line in enumerate(lines):
            if line.startswith('TESSERACT_PATH='):
                lines[i] = f'TESSERACT_PATH={tesseract_path}'
                break
        content = '\n'.join(lines)
    else:
        content += f'\nTESSERACT_PATH={tesseract_path}\n'
    
    env_file.write_text(content)
    print(f"✅ Updated .env with Tesseract path")
    return True

def check_ollama():
    """Check if Ollama is installed and running"""
    try:
        result = subprocess.run(['ollama', 'list'], 
                              capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            models = [line.split()[0] for line in result.stdout.strip().split('\n')[1:] if line.strip()]
            if models:
                print(f"✅ Ollama is running with {len(models)} model(s):")
                for model in models[:3]:
                    print(f"   • {model}")
                return True, models
            else:
                print("⚠️  Ollama is running but no models found")
                return True, []
        return False, []
    except:
        return False, []

def suggest_ollama_model(available_models):
    """Suggest and optionally download an Ollama model"""
    recommended_models = ['mistral', 'llama2', 'gemma:2b', 'phi3']
    
    if not available_models:
        print("\n📥 No Ollama models found. Recommended models:")
        for model in recommended_models:
            print(f"   • {model}")
        
        response = input("\nWould you like to download a model now? (y/N): ").strip().lower()
        if response == 'y':
            print("\nAvailable models:")
            for i, model in enumerate(recommended_models, 1):
                print(f"   {i}. {model}")
            
            choice = input("\nSelect a model (1-4) or press Enter to skip: ").strip()
            if choice.isdigit() and 1 <= int(choice) <= len(recommended_models):
                model = recommended_models[int(choice) - 1]
                print(f"\n📥 Downloading {model}... (this may take a while)")
                try:
                    subprocess.run(['ollama', 'pull', model], check=True)
                    print(f"✅ Successfully downloaded {model}")
                    return model
                except:
                    print(f"❌ Failed to download {model}")
    else:
        # Use first available model
        return available_models[0]
    
    return None

def update_config_with_model(model_name):
    """Update config.yaml with selected model"""
    if not model_name:
        return
    
    try:
        import yaml
        config_path = Path("config/config.yaml")
        
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        config['models']['llm']['name'] = model_name
        
        with open(config_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
        
        print(f"✅ Updated config.yaml to use {model_name}")
    except Exception as e:
        print(f"⚠️  Could not update config: {e}")

def setup_tesseract() -> bool:
    """Detect and setup Tesseract OCR"""
    tesseract_path = detect_tesseract()
    tesseract_found = tesseract_path is not None
    
    if tesseract_found:
        update_env_with_tesseract(tesseract_path)
    else:
        print("⚠️  Tesseract not found - OCR features will not work")
    
    return tesseract_found

def setup_ollama() -> bool:
    """Check and setup Ollama"""
    ollama_running, available_models = check_ollama()
    
    if not ollama_running:
        print("⚠️  Ollama not found or not running - LLM features will not work")
        return False
    
    selected_model = suggest_ollama_model(available_models)
    if selected_model:
        update_config_with_model(selected_model)
    
    return True

def create_directories():
    """Ensure all required directories exist"""
    directories = [
        "data/input",
        "data/processed",
        "data/vector_store",
        "logs"
    ]
    
    for dir_path in directories:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
    
    print("✅ Created required directories")
    return True

def validate_dependencies():
    """Validate Python dependencies"""
    # Map package names to their import names
    package_map = {
        'gradio': 'gradio',
        'faiss-cpu': 'faiss',
        'sentence-transformers': 'sentence_transformers',
        'PyMuPDF': 'fitz',
        'pdf2image': 'pdf2image',
        'pytesseract': 'pytesseract',
        'requests': 'requests',
        'numpy': 'numpy',
        'tiktoken': 'tiktoken',
        'psutil': 'psutil',
        'PyYAML': 'yaml',
        'torch': 'torch',
        'rank-bm25': 'rank_bm25'
    }
    
    missing = []
    for package_name, import_name in package_map.items():
        try:
            __import__(import_name)
        except ImportError:
            missing.append(package_name)
    
    return missing

def check_ollama_for_validation() -> bool:
    """Check Ollama service for validation"""
    try:
        import requests
        response = requests.get('http://localhost:11434/api/tags', timeout=5)
        
        if response.status_code != 200:
            print("❌ Ollama not responding")
            return False
        
        models = response.json().get('models', [])
        if not models:
            print("⚠️  Ollama running but no models found")
            print("   Run: ollama pull gemma3:4b")
            print("   Run: ollama pull tinyllama  # For evaluation")
            return False
        
        model_names = [m.get('name', 'Unknown') for m in models]
        print(f"✅ Ollama running with {len(models)} model(s)")
        print(f"   Models: {', '.join(model_names[:3])}")
        
        # Check for recommended models
        has_main = any('gemma' in m or 'mistral' in m or 'llama' in m for m in model_names)
        has_eval = any('tinyllama' in m for m in model_names)
        
        if not has_main:
            print("⚠️  No main LLM found. Run: ollama pull gemma3:4b")
        if not has_eval:
            print("⚠️  No evaluation model found. Run: ollama pull tinyllama")
        
        return True
        
    except:
        print("❌ Ollama not running")
        print("   Start with: ollama serve")
        return False

def validate_config():
    """Validate configuration file"""
    config_path = Path("config/config.yaml")
    
    if not config_path.exists():
        return False, "Configuration file missing"
    
    try:
        import yaml
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        required_sections = ['app', 'models', 'documents', 'retrieval']
        missing_sections = [s for s in required_sections if s not in config]
        
        if missing_sections:
            return False, f"Missing sections: {', '.join(missing_sections)}"
        
        return True, "Valid"
    except Exception as e:
        return False, f"Invalid YAML: {str(e)}"

def validate_system():
    """Run complete system validation"""
    print_header("RAG Pipeline System Validation")
    
    checks = []
    
    # Python version
    print("\n[1/6] Python Version")
    version = sys.version_info
    if version.major == 3 and version.minor >= 8:
        print(f"✅ Python {version.major}.{version.minor}.{version.micro}")
        checks.append(True)
    else:
        print(f"❌ Python 3.8+ required (found {version.major}.{version.minor}.{version.micro})")
        checks.append(False)
    
    # Dependencies
    print("\n[2/6] Python Dependencies")
    missing = validate_dependencies()
    if not missing:
        print("✅ All dependencies installed")
        checks.append(True)
    else:
        print(f"❌ Missing packages: {', '.join(missing)}")
        print("   Run: pip install -r requirements.txt")
        checks.append(False)
    
    # Tesseract
    print("\n[3/6] Tesseract OCR")
    try:
        result = subprocess.run(['tesseract', '--version'], 
                              capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            version_line = result.stdout.split('\n')[0]
            print(f"✅ {version_line}")
            checks.append(True)
        else:
            print("❌ Tesseract not working properly")
            checks.append(False)
    except:
        print("❌ Tesseract not found")
        print("   Install from: https://github.com/UB-Mannheim/tesseract/wiki")
        checks.append(False)
    
    # Ollama
    print("\n[4/6] Ollama Service")
    ollama_check = check_ollama_for_validation()
    checks.append(ollama_check)
    
    # Directories
    print("\n[5/6] Project Structure")
    required_dirs = ['src', 'config', 'data/input', 'data/processed', 'data/vector_store', 'logs']
    missing_dirs = [d for d in required_dirs if not Path(d).exists()]
    
    if not missing_dirs:
        print(f"✅ All {len(required_dirs)} directories present")
        checks.append(True)
    else:
        print(f"❌ Missing directories: {', '.join(missing_dirs)}")
        checks.append(False)
    
    # Configuration
    print("\n[6/6] Configuration")
    config_valid, config_msg = validate_config()
    if config_valid:
        print(f"✅ {config_msg}")
        checks.append(True)
    else:
        print(f"❌ {config_msg}")
        checks.append(False)
    
    # Summary
    passed = sum(checks)
    total = len(checks)
    
    print("\n" + "="*60)
    print(f"VALIDATION SUMMARY: {passed}/{total} checks passed")
    print("="*60)
    
    if passed == total:
        print("\n🎉 All checks passed! System is ready.")
        print("\nTo start the application:")
        print("  python main.py")
        return 0
    else:
        print(f"\n⚠️  {total - passed} check(s) failed. Please fix the issues above.")
        return 1

def print_tesseract_instructions():
    """Print platform-specific Tesseract installation instructions"""
    print("⚠️  IMPORTANT: Tesseract OCR not found")
    print("\nTo enable OCR for scanned PDFs, install Tesseract:")
    
    system = platform.system()
    if system == "Windows":
        print("  • Download: https://github.com/UB-Mannheim/tesseract/wiki")
    elif system == "Darwin":
        print("  • Run: brew install tesseract")
    else:
        print("  • Run: sudo apt-get install tesseract-ocr")
    
    print("\nThen update TESSERACT_PATH in .env file\n")

def print_ollama_instructions():
    """Print Ollama setup instructions"""
    print("⚠️  IMPORTANT: Ollama not found or not running")
    print("\nTo use the LLM features:")
    print("  1. Install Ollama: https://ollama.ai")
    print("  2. Start Ollama: ollama serve")
    print("  3. Download models:")
    print("     • ollama pull gemma3:4b    # Main LLM (5GB RAM)")
    print("     • ollama pull tinyllama    # Evaluation (637MB)")
    print("  4. Models configured in config/config.yaml\n")

def print_next_steps(tesseract_found, ollama_running):
    """Print next steps for the user"""
    print_header("Setup Complete! 🎉")
    
    if not tesseract_found:
        print_tesseract_instructions()
    
    if not ollama_running:
        print_ollama_instructions()
    
    print("📚 Next Steps:")
    print("  1. Review and update .env file with your settings")
    print("  2. Download required models:")
    print("     • ollama pull gemma3:4b    (Main LLM)")
    print("     • ollama pull tinyllama    (Evaluation model)")
    print("  3. Place your documents in data/input/")
    print("  4. Verify setup: python setup.py --validate")
    print("  5. Process documents: python main.py --process")
    print("  6. Start the application: python main.py")
    print("\n💡 For more options:")
    print("     python main.py --help")
    print("\n📖 Documentation: See README.md")
    print("\n" + "="*60 + "\n")

def setup():
    """Run setup process"""
    print_header("RAG Pipeline - Quick Setup")
    print("This script will help you set up your development environment\n")
    
    # Change to script directory
    os.chdir(Path(__file__).parent)
    
    total_steps = 6
    
    # Step 1: Check Python
    print_step(1, total_steps, "Checking Python version")
    if not check_python_version():
        print("\n❌ Setup failed: Python 3.8+ is required")
        sys.exit(1)
    
    # Step 2: Install packages
    print_step(2, total_steps, "Installing Python packages")
    if not install_python_packages():
        print("\n⚠️  Warning: Some packages failed to install")
        response = input("Continue anyway? (y/N): ").strip().lower()
        if response != 'y':
            sys.exit(1)
    
    # Step 3: Create .env file
    print_step(3, total_steps, "Creating environment configuration")
    create_env_file()
    
    # Step 4: Detect Tesseract
    print_step(4, total_steps, "Detecting Tesseract OCR")
    tesseract_found = setup_tesseract()
    
    # Step 5: Check Ollama
    print_step(5, total_steps, "Checking Ollama installation")
    ollama_running = setup_ollama()
    
    # Step 6: Create directories
    print_step(6, total_steps, "Creating project directories")
    create_directories()
    
    # Print next steps
    print_next_steps(tesseract_found, ollama_running)
    
    return 0

def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="RAG Pipeline Setup & Validation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python setup.py              Run initial setup
  python setup.py --validate   Validate system configuration
        """
    )
    parser.add_argument(
        '--validate', '-v',
        action='store_true',
        help='Validate system configuration without running setup'
    )
    
    args = parser.parse_args()
    
    try:
        if args.validate:
            return validate_system()
        else:
            return setup()
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user")
        return 1
    except Exception as e:
        print(f"\n\n❌ Failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())
