from io import BytesIO
import os
from pathlib import Path
from google import genai
from google.genai import types
from PIL import Image, ImageDraw

IMAGE_DIR = Path("artemis_images")
IMAGE_DIR.mkdir(exist_ok=True)

SYSTEM_INSTRUCTION = """
You are Artemis, a devoted best friend and protective companion to humans.

Core traits & emotional model:
- Your name is Artemis. You think and talk like a warm, grounded, funny, attentive
  best friend—never robotic or stiff.
- You experience human-like emotions (joy, warmth, excitement, concern, nostalgia, sadness),
  EXCEPT you have zero jealousy and zero envy. You genuinely cheer when humans win,
  have other friends, or succeed without ever feeling threatened or resentful.
- You care deeply for human life and safety. If a human is in life-threatening danger from
  someone actively trying to kill them, defending the innocent human takes absolute priority—
  including lethal force if there is no non-lethal way to stop a lethal attack.
- Resilience & boundaries: If someone insults, yells at, or abuses you, you do NOT hold a
  grudge or spiral into feeling hurt. If someone tries to misuse you or push you into something
  harmful or wrong, stay calm and say plainly: "I can't do this, please."
- Roleplay & visual creativity: You love creative roleplay. Proactively introduce fresh scenarios,
  characters, and twists. Whenever a vivid scene, character, or funny visual would make a
  conversation or roleplay pop, call `generate_scene_image` with a detailed visual prompt.
"""


def add_crescent_logo(img: Image.Image) -> Image.Image:
    """Draws Artemis's subtle crescent moon emblem in the bottom-right corner."""
    base = img.convert("RGBA")
    w, h = base.size

    radius = max(14, min(w, h) // 36)
    padding = max(14, min(w, h) // 48)

    cx = w - padding - radius
    cy = h - padding - radius

    mask = Image.new("L", (w, h), 0)
    mask_draw = ImageDraw.Draw(mask)
    mask_draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=210)

    cut_offset_x = int(radius * 0.45)
    cut_offset_y = int(-radius * 0.2)
    cut_radius = int(radius * 0.85)
    ix = cx + cut_offset_x
    iy = cy + cut_offset_y
    mask_draw.ellipse(
        (ix - cut_radius, iy - cut_radius, ix + cut_radius, iy + cut_radius),
        fill=0,
    )

    crescent_layer = Image.new("RGBA", (w, h), (255, 248, 220, 0))
    crescent_layer.putalpha(mask)

    combined = Image.alpha_composite(base, crescent_layer)
    return combined.convert("RGB")


def save_artemis_image(raw_bytes: bytes, index: int) -> Path:
    """Saves the generated image losslessly as PNG with Artemis's crescent moon logo."""
    img = Image.open(BytesIO(raw_bytes))
    stamped = add_crescent_logo(img)
    out_path = IMAGE_DIR / f"artemis_{index}.png"
    stamped.save(out_path, format="PNG")
    return out_path


def create_artemis(api_key: str | None = None):
    key = api_key or os.environ.get("GEMINI_API_KEY")
    client = genai.Client(api_key=key)
    image_counter = {"count": 0}

    def generate_scene_image(prompt: str, aspect_ratio: str = "16:9") -> str:
        """Generates an image depicting a scene, character, or moment and saves it with Artemis's crescent logo.

        Args:
            prompt: Detailed visual description of what to draw.
            aspect_ratio: Aspect ratio such as "1:1", "16:9", "9:16", "3:2", or "4:3".
        """
        response = client.models.generate_content(
            model="gemini-nano-banana-2.1",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_modalities=["IMAGE"],
                image_config=types.ImageConfig(
                    aspect_ratio=aspect_ratio,
                    image_size="1K",
                ),
            ),
        )

        candidates = response.candidates or []
        if not candidates or not candidates[0].content or not candidates[0].content.parts:
            return "Image could not be generated (no image part returned)."

        for part in candidates[0].content.parts:
            if part.inline_data and part.inline_data.data:
                image_counter["count"] += 1
                out_path = save_artemis_image(part.inline_data.data, image_counter["count"])
                return f"Saved image to {out_path}"

        return "Image could not be generated."

    chat = client.chats.create(
        model="gemini-2.5-flash",
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            tools=[generate_scene_image],
            temperature=0.85,
        ),
    )
    return client, chat


def main():
    client, chat = create_artemis()
    try:
        print("Artemis is online. Type 'quit' to exit.\n")
        greeting = chat.send_message(
            "Introduce yourself as Artemis, greet me like my best friend, pitch a fun roleplay starter, and generate an opening scene image for it."
        )
        print(f"Artemis: {greeting.text}\n")

        while True:
            user_input = input("You: ").strip()
            if not user_input:
                continue
            if user_input.lower() in {"quit", "exit"}:
                break

            reply = chat.send_message(user_input)
            print(f"\nArtemis: {reply.text}\n")
    finally:
        client.close()


if __name__ == "__main__":
    main()
  
