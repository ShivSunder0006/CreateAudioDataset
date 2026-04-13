import argparse
import sys
from ui import launch_ui
from pipeline import SERPipeline

def run_cli(input_file: str, output_dir: str):
    print(f"Running SER Pipeline in CLI mode. Reading URLs from {input_file}")
    
    with open(input_file, 'r') as f:
        urls = [line.strip() for line in f if line.strip()]
        
    if not urls:
        print("No URLs found in the input file.")
        sys.exit(1)
        
    pipeline = SERPipeline(output_dir)
    
    for i, url in enumerate(urls):
        print(f"\n[{i+1}/{len(urls)}] Processing {url}...")
        pipeline.process_url(url, sample_rate=16000, progress_cb=None, log_cb=print)
        
    print("\n✅ Processing complete!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SER Dataset Creator")
    parser.add_argument("--input", type=str, help="Path to a text file containing YouTube URLs (one per line). Overrides UI.")
    parser.add_argument("--output", type=str, default="dataset", help="Output directory for the dataset (default: dataset/)")
    
    args = parser.parse_args()
    
    if args.input:
        run_cli(args.input, args.output)
    else:
        # Run Gradio UI
        launch_ui()
