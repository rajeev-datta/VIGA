#!/usr/bin/env python3
"""
BlenderBench Baseline Runner for AgenticVerifier.

Loads BlenderBench dataset and runs baseline generation for 3D scene generation.
"""
import os
import sys
import time
import json
import argparse
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
import subprocess

# add runners directory to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from utils.common import get_image_base64, extract_code_pieces, build_client, extra_chat_args, EFFORT_LADDER

prompt = """You are the BlenderGymGenerator—a professional Blender code agent responsible for converting an initial 3D scene into a target scene and generating it based on a provided target image. You will receive: (1) initial Python code to set up the current scene; (2) initial images displaying the current scene; and (3) target images displaying the target scene. (4) task description that describes what you need to do. Your task is to modify the code to transform the initial scene into the target scene. Please output the complete modified code."""

def load_blenderbench_dataset(base_path: str, task_name: str, test_id: Optional[str] = None) -> List[Dict]:
    """
    Load BlenderBench dataset structure.

    Args:
        base_path: Path to BlenderBench dataset root.
        task_name: Name of the task type to load.
        test_id: Optional test ID for filtering completed tasks.

    Returns:
        List of task configurations.
    """
    tasks = []
    base_path = Path(base_path)
    
    if not base_path.exists():
        print(f"Error: BlenderBench dataset path does not exist: {base_path}")
        return tasks
    
    if task_name == 'all':
        task_list = ['level1', 'level2', 'level3']
    else:
        task_list = [task_name]
        
    current_task_path = Path(f'output/blenderbench/{test_id}')
    current_task_dirs = []
    for task in task_list:
        for task_dir in current_task_path.glob(f"{task}*"):
            current_task_dir = task_dir / "scores.json"
            if os.path.exists(current_task_dir):
                current_task_dirs.append(os.path.basename(task_dir))
                
    task_dirs = []
    for task in task_list:
        for task_dir in base_path.glob(f"{task}/*"):
            if os.path.basename(task_dir) not in current_task_dirs:
                task_dirs.append((task_dir, task))

    for task_dir, task_name in task_dirs:
        # Check for required files
        start_code_path = task_dir / "start.py"
        start_renders_dir = task_dir / "renders" / "start"
        goal_renders_dir = task_dir / "renders" / "goal"
        blender_file = task_dir / "blender_file.blend"
        
        if not start_code_path.exists():
            print(f"Warning: start.py not found in {task_dir}")
            continue
            
        if not goal_renders_dir.exists() or not start_renders_dir.exists():
            print(f"Warning: renders directory not found: {goal_renders_dir}")
            continue
        
        if not blender_file.exists():
            print(f"Warning: blender_file.blend not found in {task_dir}")
            continue
            
        task_txt_path = task_dir / "task.txt"
        task_description = task_txt_path.read_text().strip() if task_txt_path.exists() else ""

        task_config = {
            "task_name": task_name,
            "task_dir": str(task_dir),
            "init_code_path": str(start_code_path),
            "init_image_path": str(start_renders_dir),
            "target_image_path": str(goal_renders_dir),
            "blender_file": str(blender_file),
            "target_description": task_description,
        }
        tasks.append(task_config)
        print(f"Found task: {task_name}/{task_dir.name}")
    
    return tasks

def run_blenderbench_task(task_config: Dict, args: argparse.Namespace) -> Tuple[str, bool, str]:
    """
    Run a single BlenderBench task using main.py
    
    Args:
        task_config: Task configuration dictionary
        args: Command line arguments
        
    Returns:
        Tuple of (task_name, success: bool, error_message: str)
    """
    task_name = task_config['task_dir'].split('/')[-1]
    print(f"\n{'='*60}")
    print(f"Running task: {task_name}")
    print(f"{'='*60}")
    
    # Prepare output directories
    output_base = os.path.join(task_config['task_dir'], "baseline")
    os.makedirs(output_base, exist_ok=True)
    if getattr(args, "skip_existing", False):
        done_name = args.model.replace('-', '_').replace('.', '_')
        if os.path.exists(os.path.join(output_base, done_name, "render1.png")):
            print(f"{task_name}: already done, skipping")
            return task_name, True, ""
    
    messages=[{"role": "system", "content": prompt}, {"role": "user", "content": [{"type": "text", "text": "Initial code: \n" + open(task_config['init_code_path']).read()}]}]
    
    messages[1]["content"].append({"type": "text", "text": "Initial images: "})
    for image_path in os.listdir(task_config['init_image_path']):
        messages[1]["content"].append({"type": "image_url", "image_url": {"url": get_image_base64(os.path.join(task_config['init_image_path'], image_path))}})
    messages[1]["content"].append({"type": "text", "text": "Target images: "})
    for image_path in os.listdir(task_config['target_image_path']):
        messages[1]["content"].append({"type": "image_url", "image_url": {"url": get_image_base64(os.path.join(task_config['target_image_path'], image_path))}})
    if task_config.get("target_description"):
        messages[1]["content"].append({"type": "text", "text": "Task description: " + task_config["target_description"]})
    
    client = build_client(args.model)
    response_text = None
    chat_kwargs = extra_chat_args(args.model)
    for attempt in range(5):
        response = client.chat.completions.create(model=args.model, messages=messages, **chat_kwargs)
        choice = response.choices[0]
        if choice.message.content:
            response_text = choice.message.content.strip()
            break
        print(f"{task_name}: empty response (finish_reason={choice.finish_reason}, usage={response.usage}, effort={chat_kwargs.get('reasoning_effort')}); retrying ({attempt + 1}/5)")
        if choice.finish_reason == "length" and chat_kwargs.get("reasoning_effort") in EFFORT_LADDER:
            chat_kwargs["reasoning_effort"] = EFFORT_LADDER[chat_kwargs["reasoning_effort"]]
        else:
            time.sleep(15)
    if response_text is None:
        raise RuntimeError(f"{task_name}: model returned no content after 5 attempts")
    with open(os.path.join(output_base, f"{args.model.replace('-', '_').replace('.', '_')}_meta.json"), "w") as f:
        json.dump({"reasoning_effort": chat_kwargs.get("reasoning_effort"), "finish_reason": choice.finish_reason,
                   "usage": response.usage.model_dump() if response.usage else None}, f, indent=2)
    code_pieces = extract_code_pieces(response_text)
    output_name = args.model.replace('-', '_').replace('.', '_')
    
    with open(os.path.join(output_base, f"{output_name}.py"), "w") as f:
        f.write(code_pieces)
    print(f"Saving code to {os.path.join(output_base, f'{output_name}.py')}")
        
    cmd = [
        args.blender_command,
        "--background", task_config['blender_file'],
        "--python", "data/blenderbench/generator_script.py",
        "--", os.path.join(output_base, f"{output_name}.py"), os.path.join(output_base, f"{output_name}")
    ]
    env = os.environ.copy()
    if args.gpu_devices:
        env["CUDA_VISIBLE_DEVICES"] = args.gpu_devices
    env["AL_LIB_LOGLEVEL"] = "0"
    subprocess.run(cmd, check=True, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"Running blender command: {cmd}")
    return task_name, True, ""
    

def run_tasks_parallel(tasks: List[Dict], args: argparse.Namespace, max_workers: int = 10) -> Tuple[int, int, List[Dict]]:
    """
    Run tasks in parallel using ThreadPoolExecutor
    
    Args:
        tasks: List of task configurations
        args: Command line arguments
        max_workers: Maximum number of parallel workers
        
    Returns:
        Tuple of (successful_tasks: int, failed_tasks: int, failed_task_details: List)
    """
    successful_tasks = 0
    failed_tasks = 0
    failed_task_details = []
    
    print(f"\nStarting parallel execution with max {max_workers} workers...")
    print(f"Total tasks: {len(tasks)}")
    
    # Use ThreadPoolExecutor for parallel execution
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks
        future_to_task = {
            executor.submit(run_blenderbench_task, task_config, args): task_config 
            for task_config in tasks
        }
        
        # Process completed tasks
        for future in as_completed(future_to_task):
            task_config = future_to_task[future]
            try:
                task_name, success, error_msg = future.result()
                if success:
                    successful_tasks += 1
                    print(f"{task_name} completed successfully")
                else:
                    failed_tasks += 1
                    failed_task_details.append({
                        "task_name": task_name,
                        "error": error_msg
                    })
                    print(f"{task_name} failed: {error_msg}")
            except Exception as e:
                failed_tasks += 1
                task_name = task_config['task_dir'].split('/')[-1]
                failed_task_details.append({
                    "task_name": task_name,
                    "error": str(e)
                })
                print(f"{task_name} failed with exception: {e}")
    
    return successful_tasks, failed_tasks, failed_task_details

def main() -> None:
    """Entry point for the BlenderBench baseline runner."""
    parser = argparse.ArgumentParser(description="BlenderBench Baseline Runner for AgenticVerifier")
    
    # Dataset parameters
    parser.add_argument("--dataset-path", default="data/blenderbench", help="Path to BlenderBench dataset root directory")
    
    # Task selection
    parser.add_argument("--task", choices=['all', 'level1', 'level2', 'level3'], default='all', help="Specific task to run")
    parser.add_argument("--model", default="gpt-4o", help="OpenAI vision model to use")
    
    # Parallel execution parameters
    parser.add_argument("--blender-command", default="utils/third_party/infinigen/blender/blender", help="Path to Blender executable")
    parser.add_argument("--skip-existing", action="store_true", help="Skip tasks that already have a baseline render for this model")
    parser.add_argument("--max-workers", type=int, default=8, help="Maximum number of parallel workers")
    parser.add_argument("--sequential", action="store_true", help="Run tasks sequentially instead of in parallel")
    
    available_gpu_devices = os.getenv("CUDA_VISIBLE_DEVICES")
    if available_gpu_devices is None:
        available_gpu_devices = "0,1,2,3,4,5,6,7"
    parser.add_argument("--gpu-devices", default=available_gpu_devices, help="GPU devices for Blender")
    
    args = parser.parse_args()
    
    # Normal execution - load dataset
    print(f"Loading BlenderBench dataset from: {args.dataset_path}")
    tasks = load_blenderbench_dataset(args.dataset_path, args.task, None)
    
    if not tasks:
        print("No valid tasks found in dataset!")
        sys.exit(1)
    
    print(f"Found {len(tasks)} tasks")
    
    # Filter tasks if specific task specified
    if args.task != 'all':
        tasks = [t for t in tasks if t["task_name"] == args.task]
        print(f"Filtered to {len(tasks)} tasks for task: {args.task}")
    
    if not tasks:
        print("No tasks match the specified filters!")
        sys.exit(1)
    
    # Run tasks
    start_time = time.time()
    
    if args.sequential:
        # Sequential execution
        print("\nRunning tasks sequentially...")
        successful_tasks = 0
        failed_tasks = 0
        failed_task_details = []
        
        for i, task_config in enumerate(tasks, 1):
            print(f"\nTask {i}/{len(tasks)}")
            task_name, success, error_msg = run_blenderbench_task(task_config, args)
            
            if success:
                successful_tasks += 1
            else:
                failed_tasks += 1
                failed_task_details.append({
                    "task_name": task_name,
                    "error": error_msg
                })
    else:
        # Parallel execution
        successful_tasks, failed_tasks, failed_task_details = run_tasks_parallel(
            tasks, args, max_workers=args.max_workers
        )
    
    end_time = time.time()
    execution_time = end_time - start_time
    
    # Summary
    print(f"\n{'='*60}")
    print("EXECUTION SUMMARY")
    print(f"{'='*60}")
    print(f"Total tasks: {len(tasks)}")
    print(f"Successful: {successful_tasks}")
    print(f"Failed: {failed_tasks}")
    print(f"Execution time: {execution_time:.2f} seconds")
    
    # Save detailed results
    results = {
        "total_tasks": len(tasks),
        "successful_tasks": successful_tasks,
        "failed_tasks": failed_tasks,
        "execution_time_seconds": execution_time,
        "failed_task_details": failed_task_details,
        "execution_mode": "sequential" if args.sequential else f"parallel_{args.max_workers}_workers"
    }
    

if __name__ == "__main__":
    main()
