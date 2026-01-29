"""
Standalone Forest Planner - decouples the ROS2 node to test on Windows

This script extracts the core forest planning algorithm from the ROS node
so it can be tested on Windows without ROS dependencies.

Usage:
    python forest_planner_standalone.py

Requirements:
    1. Install the required packages:
    pip install numpy scipy opencv-python scikit-image matplotlib tqdm
    2. Run from the repository root:
    cd ~/steward
    python src/planning/forest_planning/forest_planning/forest_planner_standalone.py
"""

import numpy as np
from time import time
from tqdm import trange
from scipy.spatial.distance import pdist, squareform
from matplotlib import pyplot as plt
from skimage.draw import disk
import cv2
from pathlib import Path


class BoundCell:
    DO_NOT_PLANT = 0
    PLANT_HERE = 1
    PASS_ONLY = 2


def create_forest_plan(
    bounds_path: str,
    imagery_path: str = None,
    heightmap_path: str = None,
    plan_resolution: float = 0.2,
    minimum_spacing: float = 1.0,
    do_plotting: bool = True,
) -> np.ndarray:
    """
    Generate a forest planting plan.

    Args:
        bounds_path: Path to the planting bounds image (grayscale)
        imagery_path: Path to satellite imagery (optional, for visualization)
        heightmap_path: Path to height map image (optional, for visualization)
        plan_resolution: Side length of cells within the plan, in meters
        minimum_spacing: Minimum spacing between seedlings, in meters
        do_plotting: Whether to show matplotlib plots

    Returns:
        numpy array representing the forest plan (1 = plant here, 0 = don't plant)
    """
    RES = plan_resolution
    MINIMUM_SPACING_METERS = minimum_spacing
    MINIMUM_SPACING_PX = np.floor(MINIMUM_SPACING_METERS / RES)

    print(f"Generating Forest Plan with {MINIMUM_SPACING_METERS} meter spacing")
    print(f"Resolution: {RES} m/px, Minimum spacing: {MINIMUM_SPACING_PX} px")
    start_time = time()

    # Read bounds map from disk (grayscale)
    bounds = cv2.imread(bounds_path, 0)  # "0" means grayscale mode
    if bounds is None:
        raise FileNotFoundError(f"Could not read bounds image: {bounds_path}")

    # Optionally load imagery and heightmap for visualization
    imagery = None
    heightmap = None
    if imagery_path:
        imagery = cv2.imread(imagery_path)
        if imagery is not None:
            imagery = cv2.cvtColor(imagery, cv2.COLOR_BGR2RGB)  # Convert for matplotlib
    if heightmap_path:
        heightmap = cv2.imread(heightmap_path)
        if heightmap is not None:
            heightmap = cv2.cvtColor(heightmap, cv2.COLOR_BGR2RGB)

    # Map bounds to classification scheme:
    # 0 = don't enter, 1 = plant here, 2 = enter but don't plant
    bounds_classified = bounds.copy()
    bounds_classified[bounds > 250] = BoundCell.PLANT_HERE
    bounds_classified[bounds > 100] = BoundCell.PASS_ONLY
    bounds_classified = bounds_classified.astype(np.uint8)

    if bounds_classified.shape[0] != bounds_classified.shape[1]:
        print("Warning: Planting bounds map is not square.")

    GRID_SIZE = bounds_classified.shape[0]  # px
    print(f"Grid size: {GRID_SIZE} x {GRID_SIZE} px")

    # Create the plan array
    plan = np.zeros_like(bounds_classified)

    current_seedling_count = 0
    rng = np.random.default_rng()

    # Heuristic for max iterations - algorithm asymptotically approaches max density
    MAX_ITERS = int(GRID_SIZE**2 / 10)
    print(f"Running {MAX_ITERS} iterations...")

    for i in trange(MAX_ITERS):
        # Pick a random pixel
        random_idx = rng.uniform(low=0, high=GRID_SIZE, size=2)
        random_idx = np.floor(random_idx).astype(int)

        # Check if within planting bounds
        if bounds_classified[random_idx[0], random_idx[1]] != BoundCell.PLANT_HERE:
            continue

        # Check if too close to another seedling
        nearby_cells = disk(
            center=random_idx, radius=MINIMUM_SPACING_PX, shape=plan.shape
        )
        seedling_nearby = np.sum(plan[nearby_cells]) > 0

        if seedling_nearby:
            continue

        # Mark this cell as planted
        plan[random_idx[0], random_idx[1]] = 1
        current_seedling_count += 1

    elapsed = time() - start_time
    print(f"Forest Plan generated with {current_seedling_count} seedlings in {elapsed:.2f}s")

    # Calculate density statistics
    plantable_area_px = np.sum(bounds_classified == BoundCell.PLANT_HERE)
    plantable_area_m2 = plantable_area_px * (RES ** 2)
    density = current_seedling_count / plantable_area_m2 if plantable_area_m2 > 0 else 0
    print(f"Plantable area: {plantable_area_m2:.1f} m², Density: {density:.2f} seedlings/m²")

    if do_plotting:
        fig, axs = plt.subplots(ncols=2, nrows=2, figsize=(10.0, 10.0), layout="constrained")

        axs[0, 0].set_title("Planting bounds")
        axs[0, 0].imshow(bounds_classified, cmap='viridis')

        if heightmap is not None:
            axs[1, 0].imshow(heightmap)
            axs[1, 0].set(title="Height map")
        else:
            axs[1, 0].text(0.5, 0.5, "No heightmap", ha='center', va='center')
            axs[1, 0].set(title="Height map (not loaded)")

        if imagery is not None:
            axs[1, 1].imshow(imagery)
            axs[1, 1].set(title="Satellite imagery")
        else:
            axs[1, 1].text(0.5, 0.5, "No imagery", ha='center', va='center')
            axs[1, 1].set(title="Satellite imagery (not loaded)")

        # Show plan with seedling locations
        axs[0, 1].imshow(plan, cmap='Greens')
        print(f"Displaying {current_seedling_count} seedlings in plot.")
        axs[0, 1].set(title=f"Forest plan ({current_seedling_count} seedlings)")

        # Remove ticks for cleaner look
        for ax in axs.flat:
            ax.set_xticks([])
            ax.set_yticks([])

        plt.suptitle(f"Forest Planner Output\nSpacing: {minimum_spacing}m, Resolution: {plan_resolution}m/px")
        plt.show()

    return plan


def main():
    # Default paths relative to repository root
    # Adjust these paths based on where you run the script from
    repo_root = Path(__file__).parent.parent.parent.parent.parent  # Navigate up to steward/

    bounds_path = repo_root / "data" / "maps" / "flagstaff" / "planting-bounds.jpg"
    imagery_path = repo_root / "data" / "maps" / "flagstaff" / "imagery.jpg"
    heightmap_path = repo_root / "data" / "maps" / "flagstaff" / "heightmap.jpg"

    print(f"Looking for data in: {repo_root / 'data'}")
    print(f"Bounds path: {bounds_path} (exists: {bounds_path.exists()})")

    if not bounds_path.exists():
        # Try current working directory
        print("Trying current working directory...")
        bounds_path = Path("data/maps/flagstaff/planting-bounds.jpg")
        imagery_path = Path("data/maps/flagstaff/imagery.jpg")
        heightmap_path = Path("data/maps/flagstaff/heightmap.jpg")

    if not bounds_path.exists():
        print("\nError: Could not find planting bounds image.")
        print("Please run this script from the repository root directory,")
        print("or modify the paths in the script.")
        print("\nExpected structure:")
        print("  steward/")
        print("    data/maps/flagstaff/")
        print("      planting-bounds.jpg")
        print("      imagery.jpg")
        print("      heightmap.jpg")
        return

    plan = create_forest_plan(
        bounds_path=str(bounds_path),
        imagery_path=str(imagery_path) if imagery_path.exists() else None,
        heightmap_path=str(heightmap_path) if heightmap_path.exists() else None,
        plan_resolution=0.2,  # meters per pixel
        minimum_spacing=1.0,  # meters between seedlings
        do_plotting=True,
    )

    # Save the plan to repo root
    output_path = repo_root / "forest_plan_output.png"
    cv2.imwrite(str(output_path), (plan * 255).astype(np.uint8))
    print(f"Plan saved to: {output_path}")


if __name__ == "__main__":
    main()
