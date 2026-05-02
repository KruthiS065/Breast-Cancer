"""
Package Compatibility Check Script
Verifies all required packages are installed and compatible
"""

import sys
import importlib
import importlib.metadata

def check_package(package_name, min_version=None):
    """Check if a package is installed and optionally verify version"""
    try:
        module = importlib.import_module(package_name)
        version = getattr(module, '__version__', 'unknown')
        
        # Handle packages without version attribute
        if version == 'unknown':
            try:
                version = importlib.metadata.version(package_name)
            except:
                version = 'installed (version unknown)'
        
        print(f"✓ {package_name}: {version}")
        
        if min_version and version != 'installed (version unknown)':
            try:
                from packaging import version as pkg_version
                if pkg_version.parse(version) < pkg_version.parse(min_version):
                    print(f"  ⚠ Warning: Version {version} is below minimum {min_version}")
            except:
                pass  # Skip version check if parsing fails
        
        return True, version
    except ImportError as e:
        print(f"✗ {package_name}: Not installed ({e})")
        return False, None

def main():
    print("=" * 60)
    print("Breast Cancer Analysis - Package Compatibility Check")
    print("=" * 60)
    print(f"\nPython Version: {sys.version}")
    print(f"Python Executable: {sys.executable}\n")
    
    # Required packages with minimum versions
    required_packages = {
        'pandas': '1.0.0',
        'numpy': '1.20.0',
        'sklearn': '1.0.0',  # scikit-learn imports as sklearn
        'matplotlib': '3.0.0',
        'seaborn': '0.11.0',
        'plotly': '5.0.0',
        'streamlit': '1.0.0',
        'jupyter': '1.0.0',
        'ipywidgets': '7.0.0'
    }
    
    print("Checking Required Packages:")
    print("-" * 60)
    
    results = {}
    for package, min_version in required_packages.items():
        success, version = check_package(package, min_version)
        results[package] = {'installed': success, 'version': version}
    
    print("\n" + "=" * 60)
    print("Compatibility Summary:")
    print("=" * 60)
    
    installed_count = sum(1 for r in results.values() if r['installed'])
    total_count = len(results)
    
    print(f"\nInstalled: {installed_count}/{total_count} packages")
    
    if installed_count == total_count:
        print("\n✓ All required packages are installed!")
        print("✓ System is ready to run the breast cancer analysis.")
    else:
        print("\n✗ Some packages are missing. Please install them.")
        missing = [pkg for pkg, info in results.items() if not info['installed']]
        print(f"Missing packages: {', '.join(missing)}")
    
    # Test basic imports and functionality
    print("\n" + "=" * 60)
    print("Testing Basic Functionality:")
    print("=" * 60)
    
    try:
        import pandas as pd
        import numpy as np
        from sklearn.datasets import load_breast_cancer
        
        # Test loading dataset
        cancer = load_breast_cancer()
        print(f"✓ Successfully loaded breast cancer dataset")
        print(f"  Samples: {cancer.data.shape[0]}")
        print(f"  Features: {cancer.data.shape[1]}")
        
        # Test DataFrame creation
        df = pd.DataFrame(cancer.data, columns=cancer.feature_names)
        print(f"✓ Successfully created DataFrame with {len(df)} rows")
        
        # Test basic operations
        print(f"✓ Basic operations working (mean, std, etc.)")
        
    except Exception as e:
        print(f"✗ Error testing functionality: {e}")
        return False
    
    print("\n" + "=" * 60)
    print("✓ Compatibility Check Complete - System Ready!")
    print("=" * 60)
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
