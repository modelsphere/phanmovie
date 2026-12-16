#!/bin/bash
# Quick launcher for LoRA comparison test suite

set -e

# Color codes for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo -e "${GREEN}==================================================================${NC}"
echo -e "${GREEN}    LoRA Enhancement Comparison Test Suite${NC}"
echo -e "${GREEN}==================================================================${NC}"
echo ""

# Check for API token
if [ -z "$PHANMOVIE_API_TOKEN" ]; then
    echo -e "${YELLOW}Warning: PHANMOVIE_API_TOKEN environment variable is not set.${NC}"
    echo -e "${YELLOW}Some services may reject requests without authentication.${NC}"
    echo ""
    read -p "Continue anyway? (y/N) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# Default configuration
BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
DURATION="${DURATION:-5}"
RESOLUTION="${RESOLUTION:-720p}"
MAX_WORKERS="${MAX_WORKERS:-4}"

echo "Configuration:"
echo "  Base URL:     $BASE_URL"
echo "  Duration:     ${DURATION}s"
echo "  Resolution:   $RESOLUTION"
echo "  Max Workers:  $MAX_WORKERS"
echo ""
echo -e "${YELLOW}Override with environment variables: BASE_URL, DURATION, RESOLUTION, MAX_WORKERS${NC}"
echo ""

# Confirm before starting
read -p "Start generation? (Y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Nn]$ ]]; then
    echo "Aborted."
    exit 0
fi

# Run the test
echo ""
echo -e "${GREEN}Starting video generation...${NC}"
echo ""

python tests/test_lora_comparison.py \
    --base-url "$BASE_URL" \
    --duration "$DURATION" \
    --resolution "$RESOLUTION" \
    --max-workers "$MAX_WORKERS"

EXIT_CODE=$?

echo ""
if [ $EXIT_CODE -eq 0 ]; then
    echo -e "${GREEN}==================================================================${NC}"
    echo -e "${GREEN}    ✓ All comparison pairs generated successfully!${NC}"
    echo -e "${GREEN}==================================================================${NC}"
else
    echo -e "${RED}==================================================================${NC}"
    echo -e "${RED}    ✗ Some video generations failed (exit code: $EXIT_CODE)${NC}"
    echo -e "${RED}==================================================================${NC}"
fi

exit $EXIT_CODE
