#!/usr/bin/env python3
"""
Stop script for RAG Pipeline
Kills any process running on the web interface port
"""

import sys
import psutil
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.core.settings import settings
from src.core.utils import logger_instance

logger = logger_instance.get_logger("Stop")


def flush_logs():
    """Flush all log handlers to ensure logs are written to disk"""
    try:
        # Get all loggers and flush their handlers
        loggers = [logging.getLogger()] + [logging.getLogger(name) for name in logging.root.manager.loggerDict]
        
        for logger_obj in loggers:
            if hasattr(logger_obj, 'handlers'):
                for handler in logger_obj.handlers:
                    if hasattr(handler, 'flush'):
                        handler.flush()
        
        print("✅ Flushed all log files")
        return True
    except Exception as e:
        print(f"⚠️  Warning: Could not flush logs: {e}")
        return False


def _is_ollama_process(proc):
    """Check if process is an Ollama serve process"""
    try:
        if proc.name().lower() not in ['ollama.exe', 'ollama']:
            return False
        
        cmdline = proc.cmdline()
        return 'serve' in cmdline or len(cmdline) == 1
    except:
        return False

def _terminate_process(proc, process_name):
    """Terminate a process and wait for it to stop"""
    try:
        print(f"Found {process_name} process: {proc.name()} (PID: {proc.pid})")
        print(f"Stopping {process_name}...")
        proc.terminate()
        proc.wait(timeout=5)
        print(f"Successfully stopped {process_name}")
        return True
    except Exception as e:
        logger.warning(f"Error stopping {process_name}: {e}")
        return False

def stop_ollama():
    """Stop Ollama processes"""
    print("Looking for Ollama processes...")
    
    try:
        for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
            try:
                if _is_ollama_process(proc):
                    if _terminate_process(proc, "Ollama"):
                        return True
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
        
        print("No Ollama process found")
        return False
        
    except Exception as e:
        print(f"Error stopping Ollama: {e}")
        return False


def _process_uses_port(proc, port):
    """Check if process is using the specified port"""
    try:
        for conn in proc.connections(kind='inet'):
            if conn.laddr and conn.laddr.port == port:
                return True
    except:
        pass
    return False

def stop_server(port=None):
    """Stop the RAG Pipeline server"""
    port = port or settings.ui.port
    
    print(f"Looking for processes on port {port}...")
    
    try:
        for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
            try:
                if not _process_uses_port(proc, port):
                    continue
                
                print(f"Found process: {proc.name()} (PID: {proc.pid})")
                print(f"Killing process...")
                proc.kill()
                proc.wait(timeout=5)
                print(f"Successfully stopped server on port {port}")
                return True
                
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
            except Exception as e:
                logger.warning(f"Error checking process {proc.pid}: {e}")
                continue
        
        print(f"No process found running on port {port}")
        return False
        
    except Exception as e:
        print(f"Error stopping server: {e}")
        return False


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Stop RAG Pipeline server")
    parser.add_argument(
        '--port', '-p',
        type=int,
        default=None,
        help='Port number to stop (default: from config)'
    )
    
    args = parser.parse_args()
    
    # Stop both server and Ollama
    server_stopped = stop_server(args.port)
    ollama_stopped = stop_ollama()
    flush_logs()
    
    success = server_stopped or ollama_stopped
    sys.exit(0 if success else 1)
