#!/usr/bin/env bash
#################################################
# SfM Training Pipeline - Optimized Version
# Đọc trực tiếp từ FaceVerse3D, dùng symlink tiết kiệm bộ nhớ
#################################################

# Check arguments
if [ "$#" -lt 1 ]; then
    echo "Usage: $0 <dataset_id> [env_name] [num_cams] [--mediapipe-only|--binary-only]"
    echo ""
    echo "Examples:"
    echo "  $0 001_01                      # Auto-detect env, all cameras"
    echo "  $0 001_01 env_light_00001      # Specific env"
    echo "  $0 001_01 env_light_00001 10  # Specific env, 10 cameras"
    echo "  $0 001_01 env_light_00001 10 --mediapipe-only  # Chỉ train mediapipe"
    echo "  $0 001_01 env_light_00001 10 --binary-only     # Chỉ train binary"
    echo ""
    exit 1
fi

DATASET_ID="$1"
ENV_NAME="${2:-}"
NUM_CAMS="${3:-0}"  # 0 = all available
MARGIN="${4:-0.0}"

# Check for --mediapipe-only flag
MEDIAPIPE_ONLY=false
if [[ "$*" == *"--mediapipe-only"* ]]; then
    MEDIAPIPE_ONLY=true
    # Remove flag from NUM_CAMS if it was passed as 4th arg
    if [ "$NUM_CAMS" == "--mediapipe-only" ]; then
        NUM_CAMS=0
    fi
fi

# Check for --binary-only flag
BINARY_ONLY=false
if [[ "$*" == *"--binary-only"* ]]; then
    BINARY_ONLY=true
    # Remove flag from NUM_CAMS if it was passed as 4th arg
    if [ "$NUM_CAMS" == "--binary-only" ]; then
        NUM_CAMS=0
    fi
fi

# Base paths
PROJECT_ROOT="/home/nam/Project/gaussian-face"
FACEVERSE_DIR="${PROJECT_ROOT}/FaceVerse3D/${DATASET_ID}"
TRAIN_DIR="${PROJECT_ROOT}/2d-gaussian-splatting"

#######################
# Validate Input      #
#######################

if [ ! -d "$FACEVERSE_DIR" ]; then
    echo "ERROR: Dataset not found: $FACEVERSE_DIR"
    exit 1
fi

# Count available cameras
AVAILABLE_CAMS=$(ls -d "${FACEVERSE_DIR}"/cam_* 2>/dev/null | wc -l)
if [ "$AVAILABLE_CAMS" -eq 0 ]; then
    echo "ERROR: No cameras found in $FACEVERSE_DIR"
    exit 1
fi

# Adjust num_cams
if [ "$NUM_CAMS" -eq 0 ] || [ "$NUM_CAMS" -gt "$AVAILABLE_CAMS" ]; then
    NUM_CAMS=$AVAILABLE_CAMS
fi

# Auto-detect env_name from first camera
if [ -z "$ENV_NAME" ]; then
    FIRST_CAM="${FACEVERSE_DIR}/cam_00001"
    ENV_NAME=$(ls "$FIRST_CAM"/env_light_*.exr 2>/dev/null | head -n1 | xargs -I{} basename {} .exr)
    if [ -z "$ENV_NAME" ]; then
        echo "ERROR: No env_light_*.exr found in $FIRST_CAM"
        exit 1
    fi
    echo "Auto-detected: $ENV_NAME"
fi

# Verify env exists in first camera
if [ ! -f "${FACEVERSE_DIR}/cam_00001/${ENV_NAME}.exr" ]; then
    echo "ERROR: ${ENV_NAME}.exr not found in ${FACEVERSE_DIR}/cam_00001/"
    exit 1
fi

# Check for binary masks
HAS_BINARY=false
if [ -f "${FACEVERSE_DIR}/cam_00001/binary_mask.exr" ]; then
    HAS_BINARY=true
fi

# Configuration
ITERATIONS=15000
SAVE_ITERS="7000 15000"
OUTPUT_BASE="${PROJECT_ROOT}/output/${DATASET_ID}/${ENV_NAME}"

echo ""
echo "========================================="
echo " SfM Pipeline (Optimized - Symlink)"
echo "========================================="
echo "Dataset:      ${DATASET_ID}"
echo "Environment:  ${ENV_NAME}"
echo "Cameras:      ${NUM_CAMS}/${AVAILABLE_CAMS}"
echo "Binary masks: ${HAS_BINARY}"
echo "Output:       ${OUTPUT_BASE}"
echo "Face margin:  ${MARGIN}"
echo "========================================="
echo ""

# Activate virtual environment
source "${PROJECT_ROOT}/.venv/bin/activate"

#######################
# Helper Functions    #
#######################

convert_exr_to_png() {
    # Convert EXR ảnh thông thường sang PNG (với tonemap)
    local src="$1"
    local dst="$2"
    oiiotool "$src" --clamp:min=0:max=1 --colorconvert linear sRGB --powc 0.4545 -d uint8 -o "$dst" 2>/dev/null
}

convert_binary_mask() {
    # Convert binary mask EXR sang PNG (KHÔNG tonemap)
    local src="$1"
    local dst="$2"
    oiiotool "$src" --ch 0 --clamp:min=0:max=1 -d uint8 -o "$dst" 2>/dev/null
}

train_model() {
    local source_path=$1
    local model_path=$2
    local mask_dir=$3
    local mask_mode=$4
    local port=$5
    local name=$6

    echo "==========================================="
    echo "Training: ${name}"
    echo "Source: ${source_path}"
    echo "Mask: ${mask_dir} (${mask_mode})"
    echo "==========================================="

    cd "${TRAIN_DIR}"
    if python train.py \
        -s "${source_path}" \
        -m "${model_path}" \
        --iterations ${ITERATIONS} \
        --save_iterations ${SAVE_ITERS} \
        --face_only \
        --face_mask_dir "${mask_dir}" \
        --face_mask_extension .png \
        --face_mask_mode "${mask_mode}" \
        --port ${port} 2>&1; then
        echo "✓ Training completed: ${name}"
    else
        echo "✗ Training failed: ${name}"
    fi
    echo ""
}

render_model() {
    local source_path=$1
    local model_path=$2
    local mask_dir=$3
    local mask_mode=$4
    local iteration=$5
    local name=$6

    cd "${TRAIN_DIR}"
    if [ ! -d "${model_path}/point_cloud/iteration_${iteration}" ]; then
        return 0
    fi

    echo "Rendering: ${name} @ ${iteration}..."
    python render.py \
        -s "${source_path}" \
        -m "${model_path}" \
        --iteration ${iteration} \
        --face_only \
        --face_mask_dir "${mask_dir}" \
        --face_mask_extension .png \
        --face_mask_mode "${mask_mode}" \
        --skip_mesh 2>&1 && echo "✓ Rendered" || echo "✗ Failed"
}

extract_mesh() {
    local source_path=$1
    local model_path=$2
    local mask_dir=$3
    local mask_mode=$4
    local iteration=$5

    cd "${TRAIN_DIR}"
    if [ ! -d "${model_path}/point_cloud/iteration_${iteration}" ]; then
        return 0
    fi

    echo "Extracting mesh @ ${iteration}..."
    python render.py \
        -s "${source_path}" \
        -m "${model_path}" \
        --iteration ${iteration} \
        --face_only \
        --face_mask_dir "${mask_dir}" \
        --face_mask_extension .png \
        --face_mask_mode "${mask_mode}" \
        --skip_train 2>&1 && echo "✓ Mesh extracted" || echo "✗ Failed"
}

#############################
# PHASE 0: DATA PREPARATION #
#############################

echo "=== PHASE 0: DATA PREPARATION ==="
echo ""

# Clean output
rm -rf "${OUTPUT_BASE}"
mkdir -p "${OUTPUT_BASE}/images"

IMAGES_DIR="${OUTPUT_BASE}/images"

# Step 1: Convert EXR → PNG (chỉ PNG, KHÔNG tạo EXR symlink để tránh COLMAP scan)
echo "[1/4] Converting EXR to PNG..."
converted=0
for i in $(seq 1 $NUM_CAMS); do
    cam=$(printf "cam_%05d" $i)
    src_exr="${FACEVERSE_DIR}/${cam}/${ENV_NAME}.exr"
    
    if [ ! -f "$src_exr" ]; then
        echo "⚠ Skip: $src_exr not found"
        continue
    fi
    
    # Convert to PNG (cho COLMAP)
    convert_exr_to_png "$src_exr" "${IMAGES_DIR}/${cam}.png"
    
    ((converted++))
done
echo "✓ Converted $converted PNG images"

# Step 2: Run COLMAP SfM
echo ""
echo "[2/4] Running COLMAP SfM..."
python "${PROJECT_ROOT}/utils/SfM.py" --input "${OUTPUT_BASE}" --use_gpu

# Step 2.5: Tạo EXR symlinks SAU khi COLMAP xong (tránh COLMAP scan EXR)
echo ""
echo "[2.5/4] Creating EXR symlinks for training..."
for i in $(seq 1 $NUM_CAMS); do
    cam=$(printf "cam_%05d" $i)
    src_exr="${FACEVERSE_DIR}/${cam}/${ENV_NAME}.exr"
    
    if [ -f "$src_exr" ]; then
        ln -sf "$src_exr" "${IMAGES_DIR}/${cam}.exr"
    fi
done
echo "✓ EXR symlinks created"

# Step 3: Generate binary masks (nếu có và không phải mediapipe-only)
BINARY_MASKS="${OUTPUT_BASE}/binary_masks"
if [ "$HAS_BINARY" = true ] && [ "$MEDIAPIPE_ONLY" = false ]; then
    echo ""
    echo "[3/4] Processing binary masks..."
    mkdir -p "${BINARY_MASKS}"
    
    for i in $(seq 1 $NUM_CAMS); do
        cam=$(printf "cam_%05d" $i)
        src_mask="${FACEVERSE_DIR}/${cam}/binary_mask.exr"
        
        if [ -f "$src_mask" ]; then
            # Convert binary mask EXR → PNG
            convert_binary_mask "$src_mask" "${BINARY_MASKS}/${cam}.png"
        fi
    done
    echo "✓ Binary masks processed (EXR + PNG)"
elif [ "$BINARY_ONLY" = true ] && [ "$HAS_BINARY" = false ]; then
    echo ""
    echo "ERROR: --binary-only specified but no binary masks found!"
    exit 1
elif [ "$MEDIAPIPE_ONLY" = true ]; then
    echo ""
    echo "[3/4] Skipping binary masks (--mediapipe-only mode)..."
else
    echo ""
    echo "[3/4] No binary masks available, skipping..."
fi

# Step 4: Generate MediaPipe masks (nếu không phải binary-only)
MEDIAPIPE_MASKS="${OUTPUT_BASE}/face_masks_margin_${MARGIN}"
if [ "$BINARY_ONLY" = false ]; then
    echo ""
    echo "[4/4] Generating MediaPipe face masks..."
    python -m utils.face_masking \
        --input_dir "${IMAGES_DIR}" \
        --output_dir "${MEDIAPIPE_MASKS}" \
        --margin "${MARGIN}" \
        --tonemap_low 1.0 \
        --tonemap_high 99.0 \
        --tonemap_gamma 2.2
else
    echo ""
    echo "[4/4] Skipping MediaPipe masks (--binary-only mode)..."
fi

echo ""
echo "✓ Data preparation completed"
echo ""

#####################
# PHASE 1: TRAINING #
#####################

echo "=== PHASE 1: TRAINING ==="
echo ""

SFM_SOURCE="${OUTPUT_BASE}"
PORT=6046

# Training với Binary masks (nếu có và không phải mediapipe-only)
if [ "$HAS_BINARY" = true ] && [ "$MEDIAPIPE_ONLY" = false ]; then
    train_model \
        "${SFM_SOURCE}" \
        "${OUTPUT_BASE}/sfm_binary" \
        "${BINARY_MASKS}" \
        "binary" \
        $((PORT++)) \
        "SfM + Binary"
fi

# Training với MediaPipe masks (nếu không phải binary-only)
if [ "$BINARY_ONLY" = false ]; then
    train_model \
        "${SFM_SOURCE}" \
        "${OUTPUT_BASE}/sfm_mediapipe" \
        "${MEDIAPIPE_MASKS}" \
        "mediapipe" \
        $((PORT++)) \
        "SfM + MediaPipe"
fi

#####################
# PHASE 2: RENDERING#
#####################

echo "=== PHASE 2: RENDERING ==="
echo ""

for iteration in 7000 15000; do
    if [ "$HAS_BINARY" = true ] && [ "$MEDIAPIPE_ONLY" = false ]; then
        render_model "${SFM_SOURCE}" "${OUTPUT_BASE}/sfm_binary" "${BINARY_MASKS}" "binary" ${iteration} "SfM + Binary"
    fi
    if [ "$BINARY_ONLY" = false ]; then
        render_model "${SFM_SOURCE}" "${OUTPUT_BASE}/sfm_mediapipe" "${MEDIAPIPE_MASKS}" "mediapipe" ${iteration} "SfM + MediaPipe"
    fi
done

#####################
# PHASE 3: MESH     #
#####################

echo "=== PHASE 3: MESH EXTRACTION ==="
echo ""

for iteration in 7000 15000; do
    if [ "$HAS_BINARY" = true ] && [ "$MEDIAPIPE_ONLY" = false ]; then
        extract_mesh "${SFM_SOURCE}" "${OUTPUT_BASE}/sfm_binary" "${BINARY_MASKS}" "binary" ${iteration}
    fi
    if [ "$BINARY_ONLY" = false ]; then
        extract_mesh "${SFM_SOURCE}" "${OUTPUT_BASE}/sfm_mediapipe" "${MEDIAPIPE_MASKS}" "mediapipe" ${iteration}
    fi
done

####################
# SUMMARY          #
####################

echo ""
echo "==========================================="
echo " ✓ PIPELINE COMPLETED"
echo "==========================================="
echo "Dataset:     ${DATASET_ID}"
echo "Environment: ${ENV_NAME}"
echo "Results:     ${OUTPUT_BASE}/"
echo ""
echo "Outputs:"
if [ "$HAS_BINARY" = true ] && [ "$MEDIAPIPE_ONLY" = false ]; then
    echo "  - sfm_binary/    (SfM + Binary masks)"
fi
if [ "$BINARY_ONLY" = false ]; then
    echo "  - sfm_mediapipe/ (SfM + MediaPipe masks)"
fi
if [ "$MEDIAPIPE_ONLY" = true ]; then
    echo ""
    echo "Note: Only MediaPipe model trained (--mediapipe-only)"
elif [ "$BINARY_ONLY" = true ]; then
    echo ""
    echo "Note: Only Binary mask model trained (--binary-only)"
fi
echo ""
