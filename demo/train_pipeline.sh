#!/usr/bin/env bash
#################################################
# Demo Training Pipeline - Optimized for Web Demo
# Simplified version without FaceVerse3D dependencies
#################################################

set -e

# Check arguments
if [ "$#" -lt 1 ]; then
    echo "Usage: $0 <session_path> [env_name] [num_cams]"
    echo ""
    echo "Example:"
    echo "  $0 demo/data/uuid-session custom_env 0"
    exit 1
fi

SESSION_PATH="$1"
ENV_NAME="${2:-custom_env}"
NUM_CAMS="${3:-0}"  # 0 = all available

# Base paths
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INPUT_DIR="${PROJECT_ROOT}/${SESSION_PATH}"
TRAIN_DIR="${PROJECT_ROOT}/2d-gaussian-splatting"
OUTPUT_BASE="${PROJECT_ROOT}/demo/output/${SESSION_PATH}/${ENV_NAME}"

# Validate input
if [ ! -d "$INPUT_DIR" ]; then
    echo "ERROR: Session not found: $INPUT_DIR"
    exit 1
fi

# Count available images
AVAILABLE_IMGS=$(find "${INPUT_DIR}" -maxdepth 1 -type f \( -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.png" \) | wc -l)
if [ "$AVAILABLE_IMGS" -eq 0 ]; then
    echo "ERROR: No images found in $INPUT_DIR"
    exit 1
fi

# Adjust num_cams
if [ "$NUM_CAMS" -eq 0 ] || [ "$NUM_CAMS" -gt "$AVAILABLE_IMGS" ]; then
    NUM_CAMS=$AVAILABLE_IMGS
fi

# Configuration
ITERATIONS=15000
SAVE_ITERS="7000 15000"
MARGIN="0"

echo ""
echo "========================================="
echo " Demo Training Pipeline"
echo "========================================="
echo "Session:      ${SESSION_PATH}"
echo "Environment:  ${ENV_NAME}"
echo "Images:       ${NUM_CAMS}/${AVAILABLE_IMGS}"
echo "Output:       ${OUTPUT_BASE}"
echo "========================================="
echo ""

# Activate virtual environment
if [ -f "${PROJECT_ROOT}/.venv/bin/activate" ]; then
    source "${PROJECT_ROOT}/.venv/bin/activate"
fi

#############################
# PHASE 0: DATA PREPARATION #
#############################

echo "=== PHASE 0: DATA PREPARATION ==="
echo ""

# Clean and create output
rm -rf "${OUTPUT_BASE}"
mkdir -p "${OUTPUT_BASE}/images"

IMAGES_DIR="${OUTPUT_BASE}/images"

# Copy/link images
echo "[1/3] Preparing images..."
count=0
shopt -s nullglob  # Handle no match gracefully
for img in "${INPUT_DIR}"/*.jpg "${INPUT_DIR}"/*.jpeg "${INPUT_DIR}"/*.png "${INPUT_DIR}"/*.JPG "${INPUT_DIR}"/*.JPEG "${INPUT_DIR}"/*.PNG; do
    if [ -f "$img" ] && [ $count -lt $NUM_CAMS ]; then
        ((count++)) || true
        cam_name=$(printf "cam_%05d" $count)
        ext="${img##*.}"
        # Convert to lowercase using tr for portability
        ext_lower=$(echo "$ext" | tr '[:upper:]' '[:lower:]')
        cp "$img" "${IMAGES_DIR}/${cam_name}.${ext_lower}" || {
            echo "Warning: Failed to copy $img"
            continue
        }
    fi
done
shopt -u nullglob
echo "✓ Prepared $count images"

# Run COLMAP SfM
echo ""
echo "[2/3] Running COLMAP SfM..."
python -u "${PROJECT_ROOT}/utils/SfM.py" --input "${OUTPUT_BASE}" --use_gpu

# Generate MediaPipe masks
MEDIAPIPE_MASKS="${OUTPUT_BASE}/face_masks_margin_${MARGIN}"
echo ""
echo "[3/3] Generating face masks..."
python -u -m utils.face_masking \
    --input_dir "${IMAGES_DIR}" \
    --output_dir "${MEDIAPIPE_MASKS}" \
    --margin "${MARGIN}" \
    --tonemap_low 1.0 \
    --tonemap_high 99.0 \
    --tonemap_gamma 2.2

echo ""
echo "✓ Data preparation completed"
echo ""

#####################
# PHASE 1: TRAINING #
#####################

echo "=== PHASE 1: TRAINING ==="
echo ""

SFM_SOURCE="${OUTPUT_BASE}"
MODEL_PATH="${OUTPUT_BASE}/sfm_mediapipe"

cd "${TRAIN_DIR}"
echo "Training Gaussian Splatting..."
python -u train.py \
    -s "${SFM_SOURCE}" \
    -m "${MODEL_PATH}" \
    --iterations ${ITERATIONS} \
    --save_iterations ${SAVE_ITERS} \
    --face_only \
    --face_mask_dir "${MEDIAPIPE_MASKS}" \
    --face_mask_extension .png \
    --face_mask_mode "mediapipe" \
    --port 9002 2>&1

echo "✓ Training completed"
echo ""

echo "=== PHASE 2 & 3: RENDERING & MESH EXTRACTION ==="
echo ""

for iteration in 7000 15000; do
    if [ -d "${MODEL_PATH}/point_cloud/iteration_${iteration}" ]; then
        echo "Processing @ ${iteration}..."
        
        # Combined Step: Render Images & Extract Mesh
        echo "  - Rendering & Mesh Extraction..."
        python -u render.py \
            -s "${SFM_SOURCE}" \
            -m "${MODEL_PATH}" \
            --iteration ${iteration} \
            --face_only \
            --face_mask_dir "${MEDIAPIPE_MASKS}" \
            --face_mask_extension .png \
            --face_mask_mode "mediapipe" 2>&1
            
        # Note: render.py handles both by default unless --skip_mesh or --skip_train is passed
    fi
done

echo "✓ Processing completed"
echo ""

####################
# SUMMARY          #
####################

echo ""
echo "===========================================" 
echo " ✓ PIPELINE COMPLETED"
echo "===========================================" 
echo "Session: ${SESSION_PATH}"
echo "Output:  ${OUTPUT_BASE}/"
echo ""
echo "Results:"
echo "  - sfm_mediapipe/point_cloud/  (Gaussian Splatting)"
echo "  - sfm_mediapipe/train/ours_*/  (Fused meshes)"
echo ""
