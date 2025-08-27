# Kay Prompt Generator

A fashion photography prompt generation pipeline that uses AI to analyze images and create detailed prompts for image generation.

## Overview

This project analyzes fashion images using OpenAI's GPT models to extract detailed descriptions, then combines them with predefined style elements to generate new fashion photography images using FAL's image generation API.

## Features

- **Image Analysis**: Uses GPT-5 or GPT-4 to analyze fashion images and extract detailed descriptions
- **Prompt Generation**: Creates detailed prompts focusing on wardrobe, poses, environments, and lighting
- **Image Generation**: Uses FAL's Qwen-Image model with custom LoRA for generating new fashion images
- **Batch Processing**: Processes multiple images sequentially with configurable delays
- **Face Detection**: Includes utilities for filtering images with single faces
- **Result Tracking**: Maintains a CSV ledger of all generated images and their parameters

## Prerequisites

- Python 3.8 or higher
- OpenAI API key
- FAL API key

## Installation

1. Clone this repository:
```bash
git clone https://github.com/yourusername/kay-prompt-generator.git
cd kay-prompt-generator
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Create a `.env` file in the project root:
```bash
cp env.example .env
```

4. Add your API keys to the `.env` file:
```
OPENAI_API_KEY=your_openai_key_here
FAL_KEY=your_fal_key_here
```

## Usage

### Main Script

Run the main generation pipeline:

```bash
python scripts/generate_gpt5_fal.py --images-dir path/to/images --output-dir path/to/outputs
```

Options:
- `--images-dir`: Directory containing input images (default: "Images")
- `--output-dir`: Directory for generated images and ledger (default from env)
- `--openai-model`: OpenAI model to use or "choose" for interactive selection
- `--temperature`: Temperature for prompt generation (default: 0.2)
- `--max-tokens`: Maximum tokens for prompt generation (default: 500)
- `--limit`: Limit number of images to process (0 = all)
- `--sleep`: Delay between operations in seconds (default: 5.0)

### Other Scripts

- `download_display_urls.py`: Downloads images from URLs
- `filter_one_face.py`: Filters images to keep only those with a single face

## Project Structure

```
kay-prompt-generator/
├── scripts/
│   ├── generate_gpt5_fal.py    # Main generation pipeline
│   ├── download_display_urls.py # Image downloader
│   ├── filter_one_face.py      # Face detection filter
│   └── models/
│       └── deploy.prototxt     # Face detection model config
├── requirements.txt            # Python dependencies
├── env.example                # Environment variables template
├── .gitignore                 # Git ignore rules
└── README.md                  # This file
```

## Configuration

The main script uses these key parameters:

- **Subject**: "Beautiful Chinese woman named Kayan" (customizable in script)
- **Style**: Modern fashion magazine aesthetic
- **Image Size**: 1120x1440 pixels
- **LoRA Model**: Custom trained model for consistent character generation

## API Requirements

- **OpenAI API**: Used for image analysis and prompt generation
- **FAL API**: Used for image generation with Qwen-Image model

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contributing

[Add contribution guidelines if needed]

## Acknowledgments

- Uses OpenAI's GPT models for image analysis
- Uses FAL's Qwen-Image model for image generation
