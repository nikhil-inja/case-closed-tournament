#!/usr/bin/env python3
"""
Quick script to test if an agent is responding properly.
Usage: python test_agent.py <agent_name>
Example: python test_agent.py ad3
"""

import sys
import os
import time
import requests
import subprocess

def test_agent(agent_name, port=5099):
    """Test if an agent can start and respond to basic requests."""
    
    print(f"\n{'='*60}")
    print(f"Testing Agent: {agent_name}")
    print(f"{'='*60}\n")
    
    # Set up environment
    env = os.environ.copy()
    env['PORT'] = str(port)
    env['PYTHONPATH'] = os.getcwd()
    
    agent_file = f"players/{agent_name}.py"
    
    if not os.path.exists(agent_file):
        print(f"❌ Error: {agent_file} not found!")
        return False
    
    print(f"1. Starting agent on port {port}...")
    try:
        process = subprocess.Popen(
            [sys.executable, agent_file],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            cwd=os.getcwd()
        )
        print(f"   ✓ Process started (PID: {process.pid})")
    except Exception as e:
        print(f"   ❌ Failed to start: {e}")
        return False
    
    # Wait for agent to start
    print(f"\n2. Waiting for agent to initialize...")
    time.sleep(3)
    
    # Check if process is still running
    if process.poll() is not None:
        print(f"   ❌ Process died immediately!")
        stdout, stderr = process.communicate()
        if stderr:
            print(f"   Error output: {stderr.decode()[:500]}")
        return False
    print(f"   ✓ Process still running")
    
    # Test health endpoint
    print(f"\n3. Testing health endpoint (GET /)...")
    try:
        response = requests.get(f"http://localhost:{port}/", timeout=2)
        if response.status_code == 200:
            data = response.json()
            print(f"   ✓ Health check passed!")
            print(f"     - Agent Name: {data.get('agent_name', 'N/A')}")
            print(f"     - Participant: {data.get('participant', 'N/A')}")
        else:
            print(f"   ⚠️  Got status {response.status_code}")
    except requests.Timeout:
        print(f"   ❌ Timeout (>2s)")
    except requests.ConnectionError:
        print(f"   ❌ Connection failed - agent might not be listening on port {port}")
    except Exception as e:
        print(f"   ❌ Error: {e}")
    
    # Test send-move endpoint
    print(f"\n4. Testing move request (GET /send-move)...")
    try:
        start = time.time()
        response = requests.get(
            f"http://localhost:{port}/send-move",
            params={"player_number": 1, "turn_count": 1, "attempt_number": 1, "random_moves_left": 5},
            timeout=5
        )
        elapsed = time.time() - start
        
        if response.status_code == 200:
            data = response.json()
            move = data.get('move', 'N/A')
            print(f"   ✓ Move received: {move}")
            print(f"   ⏱️  Response time: {elapsed:.2f}s")
            
            if elapsed > 3.9:
                print(f"   ⚠️  WARNING: Very slow response! Tournament timeout is 4s")
            elif elapsed > 3.5:
                print(f"   ⚠️  CAUTION: Close to timeout limit")
        else:
            print(f"   ❌ Got status {response.status_code}")
    except requests.Timeout:
        print(f"   ❌ Timeout (>5s) - agent is too slow!")
    except Exception as e:
        print(f"   ❌ Error: {e}")
    
    # Cleanup
    print(f"\n5. Stopping agent...")
    try:
        process.terminate()
        process.wait(timeout=3)
        print(f"   ✓ Agent stopped cleanly")
    except:
        process.kill()
        print(f"   ⚠️  Force killed")
    
    print(f"\n{'='*60}")
    print(f"Test Complete")
    print(f"{'='*60}\n")
    
    return True


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test_agent.py <agent_name>")
        print("Example: python test_agent.py ad3")
        sys.exit(1)
    
    agent_name = sys.argv[1]
    test_agent(agent_name)


