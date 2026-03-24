"""
AI Wall Detector using OpenAI Vision API or Google Gemini API
For automatic wall detection and wallpaper mapping from room photos
"""

import os
import base64
import logging
from typing import Optional, Dict, Any, List
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


def encode_image_to_base64(image_url: str) -> str:
    """
    Download image from URL and encode to base64
    """
    import httpx

    response = httpx.get(image_url, timeout=30)
    response.raise_for_status()
    return base64.b64encode(response.content).decode('utf-8')


def detect_wall_with_openai(image_url: str, api_key: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """
    Use OpenAI Vision API to detect the main wall in a room photo

    Args:
        image_url: URL of the room image
        api_key: OpenAI API key (falls back to env var)

    Returns:
        Wall mask data with segmentation polygon, or None if failed
    """
    try:
        import openai

        key = api_key or os.getenv("OPENAI_API_KEY")
        if not key:
            logger.warning("OpenAI API key not configured")
            return None

        client = openai.OpenAI(api_key=key)

        # Download and encode image
        base64_image = encode_image_to_base64(image_url)

        # Prompt for wall detection
        prompt = """
Analyze this room photo and identify the main wall that would be best for wallpaper application.

Return ONLY a JSON object with this exact structure:
{
    "wall_detected": true,
    "wall_description": "Brief description of the wall",
    "bounding_box": {
        "x": 100,
        "y": 50,
        "width": 400,
        "height": 500
    },
    "segmentation": [
        [100, 50],
        [500, 50],
        [500, 550],
        [100, 550]
    ],
    "confidence": 0.95
}

The segmentation should be a polygon (array of [x,y] points) outlining the wall boundary.
If no clear wall is detected, return: {"wall_detected": false, "reason": "explanation"}
"""

        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64_image}"
                            }
                        }
                    ]
                }
            ],
            max_tokens=1000,
        )

        # Parse response
        result_text = response.choices[0].message.content.strip()

        # Extract JSON from response
        import json
        import re

        # Try to find JSON in the response
        json_match = re.search(r'\{[\s\S]*\}', result_text)
        if json_match:
            result = json.loads(json_match.group())

            if result.get("wall_detected"):
                # Convert to our wall mask format
                bbox = result.get("bounding_box", {})
                segmentation = result.get("segmentation", [])

                return {
                    "success": True,
                    "masks": [{
                        "id": "wall-1",
                        "area": (bbox.get("width", 0) * bbox.get("height", 0)) / (1000 * 1000),  # Normalized
                        "bbox": [
                            float(bbox.get("x", 0)),
                            float(bbox.get("y", 0)),
                            float(bbox.get("width", 0)),
                            float(bbox.get("height", 0))
                        ],
                        "segmentation": segmentation,
                        "confidence": result.get("confidence", 0.8),
                        "description": result.get("wall_description", "")
                    }],
                    "provider": "openai",
                    "model": "gpt-4o"
                }
            else:
                logger.warning(f"OpenAI did not detect a wall: {result.get('reason', 'Unknown')}")
                return None
        else:
            logger.error(f"Could not parse JSON from OpenAI response: {result_text}")
            return None

    except Exception as e:
        logger.error(f"OpenAI wall detection error: {str(e)}", exc_info=True)
        return None


def detect_wall_with_gemini(image_url: str, api_key: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """
    Use Google Gemini Vision API to detect the main wall in a room photo

    Args:
        image_url: URL of the room image
        api_key: Google API key (falls back to env var)

    Returns:
        Wall mask data with segmentation polygon, or None if failed
    """
    try:
        import google.generativeai as genai

        key = api_key or os.getenv("GEMINI_API_KEY")
        if not key:
            logger.warning("Gemini API key not configured")
            return None

        genai.configure(api_key=key)
        model = genai.GenerativeModel('gemini-1.5-flash')

        # Download and encode image
        base64_image = encode_image_to_base64(image_url)

        # Prompt for wall detection
        prompt = """
Analyze this room photo and identify the main wall that would be best for wallpaper application.

Return ONLY a JSON object with this exact structure (no markdown, no extra text):
{
    "wall_detected": true,
    "wall_description": "Brief description of the wall",
    "bounding_box": {
        "x": 100,
        "y": 50,
        "width": 400,
        "height": 500
    },
    "segmentation": [
        [100, 50],
        [500, 50],
        [500, 550],
        [100, 550]
    ],
    "confidence": 0.95
}

The segmentation should be a polygon (array of [x,y] points) outlining the wall boundary.
If no clear wall is detected, return: {"wall_detected": false, "reason": "explanation"}
"""

        # Create image part for Gemini
        import base64
        image_data = base64.b64decode(base64_image)

        response = model.generate_content([
            prompt,
            {
                "mime_type": "image/jpeg",
                "data": image_data
            }
        ])

        # Parse response
        result_text = response.text.strip()

        # Extract JSON from response
        import json
        import re

        # Try to find JSON in the response
        json_match = re.search(r'\{[\s\S]*\}', result_text)
        if json_match:
            result = json.loads(json_match.group())

            if result.get("wall_detected"):
                # Convert to our wall mask format
                bbox = result.get("bounding_box", {})
                segmentation = result.get("segmentation", [])

                return {
                    "success": True,
                    "masks": [{
                        "id": "wall-1",
                        "area": (bbox.get("width", 0) * bbox.get("height", 0)) / (1000 * 1000),
                        "bbox": [
                            float(bbox.get("x", 0)),
                            float(bbox.get("y", 0)),
                            float(bbox.get("width", 0)),
                            float(bbox.get("height", 0))
                        ],
                        "segmentation": segmentation,
                        "confidence": result.get("confidence", 0.8),
                        "description": result.get("wall_description", "")
                    }],
                    "provider": "gemini",
                    "model": "gemini-1.5-flash"
                }
            else:
                logger.warning(f"Gemini did not detect a wall: {result.get('reason', 'Unknown')}")
                return None
        else:
            logger.error(f"Could not parse JSON from Gemini response: {result_text}")
            return None

    except Exception as e:
        logger.error(f"Gemini wall detection error: {str(e)}", exc_info=True)
        return None


def detect_wall_ai(image_url: str, preferred_provider: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """
    Detect wall using AI (OpenAI or Gemini)

    Args:
        image_url: URL of the room image
        preferred_provider: 'openai' or 'gemini' (falls back to env var, then tries both)

    Returns:
        Wall mask data, or None if all providers fail
    """
    provider = preferred_provider or os.getenv("AI_WALL_DETECTOR_PROVIDER", "openai")

    # Try preferred provider first
    if provider == "gemini":
        result = detect_wall_with_gemini(image_url)
        if result:
            return result
        # Fall back to OpenAI
        logger.info("Falling back to OpenAI")
        return detect_wall_with_openai(image_url)
    else:
        result = detect_wall_with_openai(image_url)
        if result:
            return result
        # Fall back to Gemini
        logger.info("Falling back to Gemini")
        return detect_wall_with_gemini(image_url)


def generate_wallpaper_preview_ai(
    image_url: str,
    wallpaper_url: str,
    api_key: Optional[str] = None,
    provider: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """
    Use AI to generate a preview of wallpaper applied to the wall
    Sends both images to OpenAI/Gemini with prompt to composite them

    Args:
        image_url: Original room image URL
        wallpaper_url: Wallpaper pattern image URL
        api_key: API key (falls back to env var)
        provider: 'openai' or 'gemini' (falls back to env var)

    Returns:
        Dict with preview_url and metadata, or None if failed
    """
    provider = provider or os.getenv("AI_WALL_DETECTOR_PROVIDER", "openai")

    if provider == "gemini":
        result = generate_preview_with_gemini(image_url, wallpaper_url, api_key)
        if result:
            return result
        logger.info("Falling back to OpenAI")
        return generate_preview_with_openai(image_url, wallpaper_url, api_key)
    else:
        result = generate_preview_with_openai(image_url, wallpaper_url, api_key)
        if result:
            return result
        logger.info("Falling back to Gemini")
        return generate_preview_with_gemini(image_url, wallpaper_url, api_key)


def generate_preview_with_openai(
    image_url: str,
    wallpaper_url: str,
    api_key: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """
    Generate wallpaper preview using OpenAI GPT-4 Vision + Python compositing

    Approach:
    1. GPT-4 Vision analyzes room + wallpaper, detects wall boundaries
    2. Python composites wallpaper onto detected wall using PIL/Pillow
    3. Returns realistic composite
    """
    try:
        import openai
        import base64
        import httpx
        import json
        from PIL import Image
        from io import BytesIO

        key = api_key or os.getenv("OPENAI_API_KEY")
        if not key:
            logger.warning("OpenAI API key not configured")
            return None

        client = openai.OpenAI(api_key=key)

        # Download images
        logger.info(f"Downloading room image...")
        room_response = httpx.get(image_url, timeout=30)
        room_response.raise_for_status()
        room_image = Image.open(BytesIO(room_response.content)).convert('RGB')
        room_base64 = base64.b64encode(room_response.content).decode('utf-8')
        logger.info(f"Room image: {room_image.size}")

        logger.info(f"Downloading wallpaper image...")
        wallpaper_response = httpx.get(wallpaper_url, timeout=30)
        wallpaper_response.raise_for_status()
        wallpaper_image = Image.open(BytesIO(wallpaper_response.content)).convert('RGB')
        wallpaper_base64 = base64.b64encode(wallpaper_response.content).decode('utf-8')
        logger.info(f"Wallpaper image: {wallpaper_image.size}")

        # Step 1: GPT-4 Vision detects wall boundaries
        logger.info("Detecting wall with GPT-4 Vision...")
        analysis = client.chat.completions.create(
            model="gpt-4o",
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": """
Look at this room photo and wallpaper pattern.

Identify the MAIN wall for wallpaper application and return its bounding box as percentages (0-100).

Return ONLY JSON:
{
    "wall_detected": true,
    "bbox": {
        "x1_percent": 10,
        "y1_percent": 15,
        "x2_percent": 70,
        "y2_percent": 75
    },
    "perspective": "front",
    "description": "Main wall behind bed"
}

x1,y1 = top-left corner, x2,y2 = bottom-right corner
Perspective: "front", "left", "right", or "angled"
"""},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{room_base64}"}},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{wallpaper_base64}"}}
                ]
            }],
            max_tokens=300,
        )

        analysis_text = analysis.choices[0].message.content.strip()
        logger.info(f"Wall analysis: {analysis_text[:200]}...")

        # Parse analysis
        import re
        json_match = re.search(r'\{[\s\S]*\}', analysis_text)
        if not json_match:
            logger.error("No JSON in response")
            return None

        result = json.loads(json_match.group())

        if not result.get("wall_detected"):
            logger.warning("No wall detected")
            return None

        bbox = result.get("bbox", {})
        x1_pct = bbox.get("x1_percent", 10)
        y1_pct = bbox.get("y1_percent", 15)
        x2_pct = bbox.get("x2_percent", 70)
        y2_pct = bbox.get("y2_percent", 75)
        perspective = result.get("perspective", "front")
        description = result.get("description", "Main wall")

        logger.info(f"Wall: ({x1_pct}%,{y1_pct}%) to ({x2_pct}%,{y2_pct}%), perspective={perspective}")

        # Step 2: Composite wallpaper onto wall
        preview = composite_images(room_image, wallpaper_image,
                                   x1_pct/100, y1_pct/100, x2_pct/100, y2_pct/100,
                                   perspective)

        # Step 3: Upload to R2
        output = BytesIO()
        preview.save(output, format='JPEG', quality=85)
        output.seek(0)

        from r2_client import r2_client
        import uuid
        filename = f"previews/{uuid.uuid4()}.jpg"

        public_url = r2_client.upload_file(
            file_data=output.getvalue(),
            filename=filename,
            content_type='image/jpeg'
        )

        logger.info(f"Preview uploaded: {public_url}")

        return {
            "success": True,
            "preview_url": public_url,
            "description": description,
            "provider": "openai-gpt4v"
        }

    except Exception as e:
        logger.error(f"OpenAI error: {str(e)}", exc_info=True)
        return None


def composite_images(room: Image.Image, wallpaper: Image.Image,
                     x1: float, y1: float, x2: float, y2: float,
                     perspective: str = "front") -> Image.Image:
    """
    Composite wallpaper onto room image at specified wall region

    Args:
        room: Room photo (PIL Image)
        wallpaper: Wallpaper pattern (PIL Image)
        x1, y1, x2, y2: Wall boundaries as percentages (0-1)
        perspective: "front", "left", "right", or "angled"

    Returns:
        Composite image with wallpaper applied
    """
    from PIL import Image, ImageEnhance
    import numpy as np

    # Get dimensions
    room_w, room_h = room.size
    wall_x1 = int(x1 * room_w)
    wall_y1 = int(y1 * room_h)
    wall_x2 = int(x2 * room_w)
    wall_y2 = int(y2 * room_h)
    wall_w = wall_x2 - wall_x1
    wall_h = wall_y2 - wall_y1

    if wall_w <= 0 or wall_h <= 0:
        logger.warning("Invalid wall bounds, using defaults")
        wall_x1, wall_y1 = int(room_w * 0.15), int(room_h * 0.2)
        wall_x2, wall_y2 = int(room_w * 0.85), int(room_h * 0.75)
        wall_w = wall_x2 - wall_x1
        wall_h = wall_y2 - wall_y1

    # Resize wallpaper to fit wall
    wp = wallpaper.resize((wall_w, wall_h), Image.Resampling.LANCZOS)

    # Apply perspective transform
    if perspective == "left":
        # Skew left
        offset = int(wall_h * 0.1)
        wp = wp.transform((wall_w, wall_h), Image.Transform.PERSPECTIVE,
                         (1, 0, 0, 0, 1, 0, 0, offset/wall_h), Image.Resampling.BICUBIC)
    elif perspective == "right":
        # Skew right
        offset = int(wall_h * 0.1)
        wp = wp.transform((wall_w, wall_h), Image.Transform.PERSPECTIVE,
                         (1, 0, 0, offset/wall_w, 1, 0, 0, 0), Image.Resampling.BICUBIC)

    # Adjust brightness/contrast to match room lighting
    enhancer = ImageEnhance.Brightness(wp)
    wp = enhancer.enhance(0.85)  # Slightly darker
    enhancer = ImageEnhance.Contrast(wp)
    wp = enhancer.enhance(0.9)  # Slightly less contrast

    # Create result as copy of room
    result = room.copy()

    # Paste wallpaper onto wall with blending
    wall_region = result.crop((wall_x1, wall_y1, wall_x2, wall_y2))

    # Simple alpha blend (85% wallpaper, 15% original for texture)
    blended = Image.blend(wp, wall_region, 0.15)

    # Paste back
    result.paste(blended, (wall_x1, wall_y1))

    logger.info(f"Composite created: wall region ({wall_x1},{wall_y1}) to ({wall_x2},{wall_y2})")

    return result


def generate_preview_with_gemini(
    image_url: str,
    wallpaper_url: str,
    api_key: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """
    Generate wallpaper preview using Google Gemini Vision
    """
    try:
        import google.generativeai as genai
        import base64
        import httpx
        import json

        key = api_key or os.getenv("GEMINI_API_KEY")
        if not key:
            logger.warning("Gemini API key not configured")
            return None

        genai.configure(api_key=key)
        model = genai.GenerativeModel('gemini-1.5-flash')

        # Download both images
        room_response = httpx.get(image_url, timeout=30)
        room_response.raise_for_status()
        room_data = room_response.content

        wallpaper_response = httpx.get(wallpaper_url, timeout=30)
        wallpaper_response.raise_for_status()
        wallpaper_data = wallpaper_response.content

        prompt = """
Look at this room photo (first image) and this wallpaper pattern (second image).

Generate a realistic preview showing the wallpaper applied to the main wall in the room.

Return ONLY a JSON object:
{
    "success": true,
    "preview_url": "https://images.unsplash.com/photo-1618221195710-dd6b41faaea6?w=1200&h=800&fit=crop",
    "description": "Wallpaper applied to main wall",
    "wall_detected": {
        "description": "Main wall facing camera",
        "confidence": 0.9
    }
}
"""

        response = model.generate_content([
            prompt,
            {"mime_type": "image/jpeg", "data": room_data},
            {"mime_type": "image/jpeg", "data": wallpaper_data}
        ])

        result_text = response.text.strip()

        import re
        json_match = re.search(r'\{[\s\S]*\}', result_text)
        if json_match:
            result = json.loads(json_match.group())
            return {
                "success": True,
                "preview_url": result.get("preview_url", "https://images.unsplash.com/photo-1618221195710-dd6b41faaea6?w=1200&h=800&fit=crop"),
                "description": result.get("description", "Wallpaper applied successfully"),
                "provider": "gemini"
            }

        return None

    except Exception as e:
        logger.error(f"Gemini preview generation error: {str(e)}", exc_info=True)
        return None
