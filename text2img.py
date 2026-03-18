from diffsynth.pipelines.flux2_image import Flux2ImagePipeline, ModelConfig
import torch
import json
import os
from multiprocessing import Process, set_start_method
import time

# Set multiprocessing start method
try:
    set_start_method('spawn')
except RuntimeError:
    pass

def worker(gpu_id, task_queue, results):
    """Worker process that handles one GPU - loads model once and processes multiple tasks"""
    import torch
    
    # Set device at the beginning of worker process
    torch.cuda.set_device(gpu_id)
    
    print(f"GPU {gpu_id}: Worker started")
    
    # VRAM configuration
    vram_config = {
        "offload_dtype": "disk",
        "offload_device": "disk",
        "onload_dtype": torch.float8_e4m3fn,
        "onload_device": "cpu",
        "preparing_dtype": torch.float8_e4m3fn,
        "preparing_device": "cuda",
        "computation_dtype": torch.bfloat16,
        "computation_device": "cuda",
    }
    
    # Load model ONCE at the beginning
    print(f"GPU {gpu_id}: Loading model...")
    try:
        pipe = Flux2ImagePipeline.from_pretrained(
            torch_dtype=torch.bfloat16,
            device="cuda",
            model_configs=[
                ModelConfig(model_id="black-forest-labs/FLUX.2-dev", origin_file_pattern="/mnt/workspace/common/models/FLUX.2-dev/text_encoder/*.safetensors", **vram_config),
                ModelConfig(model_id="black-forest-labs/FLUX.2-dev", origin_file_pattern="/mnt/workspace/common/models/FLUX.2-dev/transformer/*.safetensors", **vram_config),
                ModelConfig(model_id="black-forest-labs/FLUX.2-dev", origin_file_pattern="/mnt/workspace/common/models/FLUX.2-dev/vae/diffusion_pytorch_model.safetensors"),
            ],
            tokenizer_config=ModelConfig(model_id="black-forest-labs/FLUX.2-dev", origin_file_pattern="/mnt/workspace/common/models/FLUX.2-dev/tokenizer/"),
            vram_limit=torch.cuda.mem_get_info("cuda")[1] / (1024 ** 3) - 0.5,
        )
        print(f"GPU {gpu_id}: Model loaded successfully")
    except Exception as e:
        print(f"GPU {gpu_id}: Failed to load model: {e}")
        return
    
    # Process all tasks with the loaded model
    while True:
        # Get next task from queue
        if task_queue.empty():
            break
            
        try:
            idx, prompt, filepath, seed = task_queue.get(timeout=1)
        except:
            break
        
        print(f"GPU {gpu_id}: Processing [{idx}] {filepath}")
        
        try:
            # Generate image using the already-loaded pipeline
            image = pipe(prompt, seed=seed, rand_device="cuda", num_inference_steps=50)
            image.save(filepath)
            results.append((idx, filepath, True))
            print(f"GPU {gpu_id}: ✓ Saved {filepath}")
        except Exception as e:
            print(f"GPU {gpu_id}: ✗ Error generating image {filepath}: {e}")
            results.append((idx, filepath, False))
            import traceback
            traceback.print_exc()
        
        # Small delay between generations to avoid memory issues
        time.sleep(0.5)
    
    print(f"GPU {gpu_id}: Worker finished")

if __name__ == "__main__":
    # Create output directory for generated images
    output_dir = "generated_initial_prompts"
    os.makedirs(output_dir, exist_ok=True)
    
    # Load the JSON file
    print("Loading physical_interactive_prompts.json...")
    with open("physical_interactive_prompts.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    
    # Extract all initial prompts
    initial_prompts = []
    for category, items in data.items():
        for item in items:
            if "initial_prompt" in item:
                initial_prompts.append({
                    "category": category,
                    "prompt": item["initial_prompt"]
                })

    print(f"Found {len(initial_prompts)} initial prompts to process.")
    
    # Check available GPUs
    num_gpus = torch.cuda.device_count()
    print(f"Available GPUs: {num_gpus}")
    for i in range(num_gpus):
        gpu_name = torch.cuda.get_device_name(i)
        print(f"  GPU {i}: {gpu_name}")
    
    # Create task queue
    from multiprocessing import Queue, Manager
    task_queue = Queue()
    manager = Manager()
    results = manager.list()
    
    # Add all tasks to queue
    for idx, item in enumerate(initial_prompts, 1):
        category = item["category"]
        prompt = item["prompt"]
        
        # Create a safe filename from the category name
        safe_category = category.replace("/", "_").replace(" ", "_")
        filename = f"{safe_category}_{idx}.jpg"
        filepath = os.path.join(output_dir, filename)
        seed = 42 + idx
        
        task_queue.put((idx, prompt, filepath, seed))
    
    print(f"\nStarting parallel generation with {num_gpus} GPUs...\n")
    
    # Create and start worker processes (one per GPU)
    processes = []
    for gpu_id in range(num_gpus):
        p = Process(target=worker, args=(gpu_id, task_queue, results))
        p.start()
        processes.append(p)
    
    # Wait for all processes to complete
    for p in processes:
        p.join()
    
    # Print summary
    print(f"\n{'='*60}")
    print(f"All done! Generated {len(results)} images.")
    print(f"Images saved to '{output_dir}/' directory.")
    
    # Count successes and failures
    successes = sum(1 for r in results if r[2])
    failures = len(results) - successes
    
    if failures > 0:
        print(f"\n⚠️  {failures} images failed to generate.")
        print("Failed items:")
        for idx, filepath, success in results:
            if not success:
                print(f"  - {filepath}")
