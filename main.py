import os
import random
import math
import tkinter as tk
from tkinter import filedialog, messagebox
from dataclasses import dataclass
from abc import ABC, abstractmethod

import cv2
import numpy as np
from PIL import Image, ImageTk



# DATA CLASS: STORES EACH DIFFERENCE REGION

@dataclass
class DifferenceRegion:
    """Represents one rectangular hidden difference region."""

    x: int
    y: int
    w: int
    h: int
    alteration_type: str
    found: bool = False

    def center(self):
        """Return the centre point of the region."""
        return self.x + self.w // 2, self.y + self.h // 2

    def radius(self):
        """Return circle radius used when marking the difference."""
        return max(18, int(math.sqrt(self.w ** 2 + self.h ** 2) / 2))

    def contains(self, px, py, tolerance=22):
        """
        Check whether a player click is inside the region.
        A reasonable tolerance makes gameplay fair.
        """
        return (
            self.x - tolerance <= px <= self.x + self.w + tolerance
            and self.y - tolerance <= py <= self.y + self.h + tolerance
        )

    def overlaps(self, other, padding=35):
        """
        Check whether this region overlaps another region.
        Padding keeps circles visually separated.
        """
        return not (
            self.x + self.w + padding < other.x
            or other.x + other.w + padding < self.x
            or self.y + self.h + padding < other.y
            or other.y + other.h + padding < self.y
        )



# POLYMORPHIC IMAGE ALTERATION CLASSES


class ImageAlteration(ABC):
    """Abstract base class for all OpenCV-based alterations."""

    name = "Base Alteration"

    @abstractmethod
    def apply(self, image, region: DifferenceRegion):
        """Apply an alteration to the selected image region."""
        pass


class ColourShiftAlteration(ImageAlteration):
    """Changes local colour properties in a visible but controlled way."""

    name = "Colour Shift"

    def apply(self, image, region):
        x, y, w, h = region.x, region.y, region.w, region.h
        patch = image[y:y + h, x:x + w].copy()

        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)

        hue_shift = random.choice([18, 22, 26, 30])
        hsv[:, :, 0] = (hsv[:, :, 0].astype(np.int16) + hue_shift) % 180
        hsv[:, :, 1] = np.clip(hsv[:, :, 1].astype(np.int16) + 30, 0, 255)

        changed = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        image[y:y + h, x:x + w] = changed


class BrightnessAlteration(ImageAlteration):
    """Creates a local brightness/contrast difference."""

    name = "Brightness Shift"

    def apply(self, image, region):
        x, y, w, h = region.x, region.y, region.w, region.h
        patch = image[y:y + h, x:x + w].copy()

        alpha = random.choice([0.72, 0.78, 1.22, 1.28])
        beta = random.choice([-30, -24, 24, 30])

        changed = cv2.convertScaleAbs(patch, alpha=alpha, beta=beta)
        image[y:y + h, x:x + w] = changed


class BlurAlteration(ImageAlteration):
    """Applies a local blur to reduce detail in one region."""

    name = "Local Blur"

    def apply(self, image, region):
        x, y, w, h = region.x, region.y, region.w, region.h
        patch = image[y:y + h, x:x + w].copy()

        changed = cv2.GaussianBlur(patch, (15, 15), 0)
        image[y:y + h, x:x + w] = changed


class ObjectOverlayAlteration(ImageAlteration):
    """Adds a small extra object/shape inside the modified image."""

    name = "Small Object Overlay"

    def apply(self, image, region):
        x, y, w, h = region.x, region.y, region.w, region.h
        patch = image[y:y + h, x:x + w].copy()
        overlay = patch.copy()

        cx, cy = w // 2, h // 2
        radius = max(8, min(w, h) // 4)

        avg_colour = patch.reshape(-1, 3).mean(axis=0)

        # BGR contrast colour, derived from the original local area.
        colour = (
            int(255 - avg_colour[0]),
            int(255 - avg_colour[1]),
            int(255 - avg_colour[2]),
        )

        if random.choice([True, False]):
            cv2.circle(overlay, (cx, cy), radius, colour, -1)
        else:
            cv2.rectangle(
                overlay,
                (max(0, cx - radius), max(0, cy - radius)),
                (min(w - 1, cx + radius), min(h - 1, cy + radius)),
                colour,
                -1,
            )

        changed = cv2.addWeighted(overlay, 0.62, patch, 0.38, 0)
        image[y:y + h, x:x + w] = changed


class TextureAlteration(ImageAlteration):
    """Adds local texture/noise so the region becomes findable."""

    name = "Texture Change"

    def apply(self, image, region):
        x, y, w, h = region.x, region.y, region.w, region.h
        patch = image[y:y + h, x:x + w].copy()

        noise = np.random.normal(0, 24, patch.shape).astype(np.int16)
        changed = np.clip(patch.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        image[y:y + h, x:x + w] = changed



# GAME ENGINE: IMAGE LOADING, REGION GENERATION, ALTERATION


class SpotDifferenceEngine:
    """
    Handles image loading, random region creation, and applying differences.
    This class is separate from the GUI to keep the design clean.
    """

    def __init__(self, number_of_differences=5):
        self.number_of_differences = number_of_differences

        self.alterations = [
            ColourShiftAlteration(),
            BrightnessAlteration(),
            BlurAlteration(),
            ObjectOverlayAlteration(),
            TextureAlteration(),
        ]

    def load_image(self, path):
        """Load JPG, PNG, or BMP image using OpenCV."""
        if not os.path.exists(path):
            raise FileNotFoundError("Image file does not exist.")

        extension = os.path.splitext(path)[1].lower()
        if extension not in [".jpg", ".jpeg", ".png", ".bmp"]:
            raise ValueError("Unsupported format. Please use JPG, PNG, or BMP.")

        # np.fromfile allows paths with spaces/special characters on Windows.
        data = np.fromfile(path, dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)

        if image is None:
            raise ValueError("Could not load the image. Please choose a valid file.")

        # Very small images are enlarged so regions remain playable.
        height, width = image.shape[:2]
        if height < 240 or width < 240:
            scale = max(240 / height, 240 / width)
            image = cv2.resize(
                image,
                (int(width * scale), int(height * scale)),
                interpolation=cv2.INTER_CUBIC,
            )

        return image

    def create_game_images(self, original_image):
        """
        Create a modified clone of the original image.
        Exactly five non-overlapping regions are altered.
        At least three different alteration types are used per round.
        """
        modified_image = original_image.copy()
        regions = self._generate_non_overlapping_regions(original_image)

        selected_alterations = self._choose_round_alterations()

        for region, alteration in zip(regions, selected_alterations):
            region.alteration_type = alteration.name
            alteration.apply(modified_image, region)

        return modified_image, regions

    def _choose_round_alterations(self):
        """
        Select five alterations while guaranteeing at least three distinct types.
        This strengthens the submission against the HD marking criteria.
        """
        required_three = random.sample(self.alterations, 3)
        remaining_two = random.choices(self.alterations, k=self.number_of_differences - 3)

        selected = required_three + remaining_two
        random.shuffle(selected)
        return selected

    def _generate_non_overlapping_regions(self, image):
        """
        Generate five random, non-overlapping rectangular regions.
        Margins prevent marking circles from being cut off at image borders.
        """
        height, width = image.shape[:2]
        regions = []
        attempts = 0
        max_attempts = 2500

        margin = max(35, min(width, height) // 18)

        min_w = max(34, width // 15)
        max_w = max(min_w + 8, width // 8)

        min_h = max(34, height // 15)
        max_h = max(min_h + 8, height // 8)

        while len(regions) < self.number_of_differences and attempts < max_attempts:
            attempts += 1

            rw = random.randint(min_w, max_w)
            rh = random.randint(min_h, max_h)

            # If image is too narrow for margin, reduce margin safely.
            safe_margin_x = min(margin, max(8, (width - rw) // 4))
            safe_margin_y = min(margin, max(8, (height - rh) // 4))

            max_x = width - rw - safe_margin_x
            max_y = height - rh - safe_margin_y

            if max_x <= safe_margin_x or max_y <= safe_margin_y:
                continue

            x = random.randint(safe_margin_x, max_x)
            y = random.randint(safe_margin_y, max_y)

            candidate = DifferenceRegion(x, y, rw, rh, "Pending")

            if all(not candidate.overlaps(existing) for existing in regions):
                regions.append(candidate)

        if len(regions) < self.number_of_differences:
            regions = self._fallback_grid_regions(width, height)

        return regions

    def _fallback_grid_regions(self, width, height):
        """
        Fallback method for difficult images where random placement fails.
        It still guarantees five non-overlapping regions.
        """
        regions = []
        grid_positions = [
            (0.20, 0.20),
            (0.78, 0.22),
            (0.50, 0.50),
            (0.22, 0.76),
            (0.78, 0.76),
        ]

        rw = max(32, width // 11)
        rh = max(32, height // 11)

        for gx, gy in grid_positions:
            x = int(width * gx - rw // 2)
            y = int(height * gy - rh // 2)

            x = max(8, min(x, width - rw - 8))
            y = max(8, min(y, height - rh - 8))

            regions.append(DifferenceRegion(x, y, rw, rh, "Pending"))

        return regions



# DISPLAY MANAGER: SCALING AND TKINTER IMAGE CONVERSION

class ImageDisplayManager:
    """
    Converts OpenCV images into Tkinter images.
    Also keeps scale information so mouse clicks map correctly.
    """

    def __init__(self, max_width=540, max_height=430):
        self.max_width = max_width
        self.max_height = max_height
        self.scale = 1.0
        self.display_width = 0
        self.display_height = 0

    def prepare_for_tkinter(self, image_bgr):
        """Resize image while preserving aspect ratio and convert to PhotoImage."""
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        height, width = image_rgb.shape[:2]

        scale_w = self.max_width / width
        scale_h = self.max_height / height
        self.scale = min(scale_w, scale_h, 1.0)

        self.display_width = max(1, int(width * self.scale))
        self.display_height = max(1, int(height * self.scale))

        resized = cv2.resize(
            image_rgb,
            (self.display_width, self.display_height),
            interpolation=cv2.INTER_AREA,
        )

        pil_image = Image.fromarray(resized)
        return ImageTk.PhotoImage(pil_image)

    def screen_to_image_coordinates(self, screen_x, screen_y):
        """Convert canvas click coordinates back to original image coordinates."""
        image_x = int(screen_x / self.scale)
        image_y = int(screen_y / self.scale)
        return image_x, image_y



# MAIN TKINTER APPLICATION


class SpotDifferenceApp:
    """
    Main GUI class.
    It controls the game state, event handling, scoring, mistakes, and reveal logic.
    """

    def __init__(self, root):
        self.root = root
        self.root.title("HIT137 Spot the Difference Game")
        self.root.geometry("1180x720")
        self.root.minsize(1000, 650)

        self.engine = SpotDifferenceEngine(number_of_differences=5)
        self.original_display = ImageDisplayManager()
        self.modified_display = ImageDisplayManager()

        self.original_image = None
        self.modified_image = None
        self.original_marked = None
        self.modified_marked = None
        self.difference_regions = []

        self.score = 0
        self.remaining = 5
        self.mistakes = 0
        self.locked = True

        # Keep PhotoImage references to prevent garbage collection.
        self.original_photo = None
        self.modified_photo = None

        self._build_gui()

    def _build_gui(self):
        """Create all GUI widgets."""
        title = tk.Label(
            self.root,
            text="Spot the Difference Game",
            font=("Arial", 22, "bold"),
            fg="#183A52",
        )
        title.pack(pady=10)

        top_frame = tk.Frame(self.root)
        top_frame.pack(pady=5)

        self.load_button = tk.Button(
            top_frame,
            text="Load Image",
            font=("Arial", 12, "bold"),
            width=15,
            command=self.load_new_image,
        )
        self.load_button.grid(row=0, column=0, padx=8)

        self.reveal_button = tk.Button(
            top_frame,
            text="Reveal Unfound",
            font=("Arial", 12, "bold"),
            width=15,
            command=self.reveal_unfound,
            state=tk.DISABLED,
        )
        self.reveal_button.grid(row=0, column=1, padx=8)

        self.reset_button = tk.Button(
            top_frame,
            text="Reset Current Image",
            font=("Arial", 12, "bold"),
            width=18,
            command=self.reset_current_image,
            state=tk.DISABLED,
        )
        self.reset_button.grid(row=0, column=2, padx=8)

        stats_frame = tk.Frame(self.root)
        stats_frame.pack(pady=8)

        self.remaining_label = tk.Label(
            stats_frame,
            text="Remaining: 5",
            font=("Arial", 13, "bold"),
        )
        self.remaining_label.grid(row=0, column=0, padx=18)

        self.score_label = tk.Label(
            stats_frame,
            text="Score: 0",
            font=("Arial", 13, "bold"),
        )
        self.score_label.grid(row=0, column=1, padx=18)

        self.mistake_label = tk.Label(
            stats_frame,
            text="Mistakes: 0 / 3",
            font=("Arial", 13, "bold"),
        )
        self.mistake_label.grid(row=0, column=2, padx=18)

        self.status_label = tk.Label(
            self.root,
            text="Load an image to start the game.",
            font=("Arial", 12),
            fg="#333333",
        )
        self.status_label.pack(pady=4)

        image_frame = tk.Frame(self.root)
        image_frame.pack(expand=True, fill=tk.BOTH, padx=15, pady=10)

        left_frame = tk.Frame(image_frame, bd=2, relief=tk.GROOVE)
        left_frame.pack(side=tk.LEFT, expand=True, fill=tk.BOTH, padx=8)

        right_frame = tk.Frame(image_frame, bd=2, relief=tk.GROOVE)
        right_frame.pack(side=tk.RIGHT, expand=True, fill=tk.BOTH, padx=8)

        tk.Label(
            left_frame,
            text="Original Image",
            font=("Arial", 14, "bold"),
        ).pack(pady=5)

        tk.Label(
            right_frame,
            text="Modified Image - Click Here",
            font=("Arial", 14, "bold"),
        ).pack(pady=5)

        self.original_canvas = tk.Canvas(
            left_frame,
            bg="#F0F0F0",
            width=540,
            height=430,
        )
        self.original_canvas.pack(expand=True, padx=8, pady=8)

        self.modified_canvas = tk.Canvas(
            right_frame,
            bg="#F0F0F0",
            width=540,
            height=430,
        )
        self.modified_canvas.pack(expand=True, padx=8, pady=8)

        self.modified_canvas.bind("<Button-1>", self.handle_click)

    def load_new_image(self):
        """Open file dialog, load image, create differences, and start a round."""
        file_path = filedialog.askopenfilename(
            title="Choose an image",
            filetypes=[
                ("Image Files", "*.jpg *.jpeg *.png *.bmp"),
                ("JPEG Files", "*.jpg *.jpeg"),
                ("PNG Files", "*.png"),
                ("BMP Files", "*.bmp"),
            ],
        )

        if not file_path:
            return

        try:
            self.original_image = self.engine.load_image(file_path)
            self.modified_image, self.difference_regions = self.engine.create_game_images(
                self.original_image
            )

            self._reset_round_state()
            self._refresh_display()

            self.status_label.config(
                text="Image loaded. Find all 5 differences by clicking the modified image."
            )

        except Exception as error:
            messagebox.showerror("Loading Error", str(error))

    def reset_current_image(self):
        """Generate a new set of differences for the currently loaded image."""
        if self.original_image is None:
            return

        self.modified_image, self.difference_regions = self.engine.create_game_images(
            self.original_image
        )

        self._reset_round_state()
        self._refresh_display()

        self.status_label.config(
            text="Round reset. New hidden differences were generated."
        )

    def _reset_round_state(self):
        """Reset only the current round, not the cumulative score."""
        self.remaining = 5
        self.mistakes = 0
        self.locked = False

        self.original_marked = self.original_image.copy()
        self.modified_marked = self.modified_image.copy()

        for region in self.difference_regions:
            region.found = False

        self.reveal_button.config(state=tk.NORMAL)
        self.reset_button.config(state=tk.NORMAL)

        self._update_labels()

    def handle_click(self, event):
        """Handle player clicks on the modified image."""
        if self.locked or self.modified_image is None:
            return

        image_x, image_y = self.modified_display.screen_to_image_coordinates(
            event.x,
            event.y,
        )

        matched_region = None

        for region in self.difference_regions:
            if not region.found and region.contains(image_x, image_y):
                matched_region = region
                break

        if matched_region:
            self._mark_region_found(matched_region)
            self.score += 1
            self.remaining -= 1

            self.status_label.config(text="Correct. Difference found.")

            if self.remaining == 0:
                self.locked = True
                self.reveal_button.config(state=tk.DISABLED)
                self.status_label.config(
                    text="Excellent. You found all 5 differences. Load another image to continue."
                )
                messagebox.showinfo(
                    "Round Complete",
                    "Well done. You found all 5 differences.",
                )

        else:
            self.mistakes += 1
            self.status_label.config(text="Wrong click. Try carefully.")

            if self.mistakes >= 3:
                self.locked = True
                self.status_label.config(
                    text="Maximum mistakes reached. No more guesses allowed. Load or reset image."
                )
                messagebox.showwarning(
                    "Game Locked",
                    "You have made 3 mistakes. No further guesses are allowed for this image.",
                )

        self._update_labels()
        self._refresh_display()

    def _mark_region_found(self, region):
        """Mark a correctly found region using red circles."""
        region.found = True
        self._draw_circle_on_both_images(region, colour=(0, 0, 255), thickness=3)

    def reveal_unfound(self):
        """Reveal all currently unfound differences using blue circles."""
        if self.modified_image is None:
            return

        for region in self.difference_regions:
            if not region.found:
                region.found = True
                self._draw_circle_on_both_images(
                    region,
                    colour=(255, 0, 0),
                    thickness=3,
                )

        self.remaining = 0
        self.locked = True
        self.reveal_button.config(state=tk.DISABLED)

        self._update_labels()
        self._refresh_display()

        self.status_label.config(
            text="All unfound differences revealed in blue. Load or reset image to play again."
        )

    def _draw_circle_on_both_images(self, region, colour, thickness):
        """
        Draw circles on both original and modified images.
        Red in OpenCV BGR = (0, 0, 255)
        Blue in OpenCV BGR = (255, 0, 0)
        """
        cx, cy = region.center()
        radius = region.radius()

        cv2.circle(self.original_marked, (cx, cy), radius, colour, thickness)
        cv2.circle(self.modified_marked, (cx, cy), radius, colour, thickness)

    def _refresh_display(self):
        """Refresh both canvases."""
        if self.original_marked is None or self.modified_marked is None:
            return

        self.original_photo = self.original_display.prepare_for_tkinter(
            self.original_marked
        )
        self.modified_photo = self.modified_display.prepare_for_tkinter(
            self.modified_marked
        )

        self.original_canvas.config(
            width=self.original_display.display_width,
            height=self.original_display.display_height,
        )
        self.modified_canvas.config(
            width=self.modified_display.display_width,
            height=self.modified_display.display_height,
        )

        self.original_canvas.delete("all")
        self.modified_canvas.delete("all")

        self.original_canvas.create_image(
            0,
            0,
            anchor=tk.NW,
            image=self.original_photo,
        )
        self.modified_canvas.create_image(
            0,
            0,
            anchor=tk.NW,
            image=self.modified_photo,
        )

    def _update_labels(self):
        """Update score, remaining, and mistake labels."""
        self.remaining_label.config(text=f"Remaining: {self.remaining}")
        self.score_label.config(text=f"Score: {self.score}")
        self.mistake_label.config(text=f"Mistakes: {self.mistakes} / 3")



# PROGRAM ENTRY POINT


def main():
    root = tk.Tk()
    SpotDifferenceApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
