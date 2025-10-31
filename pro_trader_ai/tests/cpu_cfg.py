import platform
import cpuinfo
import psutil

def get_cpu_info():
    info = cpuinfo.get_cpu_info()
    print("=== CPU Information ===")
    print(f"Brand: {info.get('brand_raw', 'N/A')}")
    print(f"Architecture: {platform.machine()}")
    print(f"Instruction Set: {info.get('arch', 'N/A')}")
    print(f"Bits: {info.get('bits', 'N/A')}")
    print(f"Cores (Physical): {psutil.cpu_count(logical=False)}")
    print(f"Cores (Logical): {psutil.cpu_count(logical=True)}")
    print(f"Max Frequency: {psutil.cpu_freq().max:.2f} MHz")
    print(f"Min Frequency: {psutil.cpu_freq().min:.2f} MHz")
    print(f"Current Frequency: {psutil.cpu_freq().current:.2f} MHz")
    print(f"L2 Cache Size: {info.get('l2_cache_size', 'N/A')}")
    print(f"L3 Cache Size: {info.get('l3_cache_size', 'N/A')}")
    print(f"Flags: {', '.join(info.get('flags', [])[:10])}...")  # Show first 10 flags

if __name__ == "__main__":
    get_cpu_info()