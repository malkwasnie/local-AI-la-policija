#!/usr/bin/env bash
set -eo pipefail

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  printf '%s\n' 'Użycie: bash start-dlstreamer.sh [--native|--docker|--sudo-docker] [MP4] [pojazdy.xml] [lightbar.xml] [wynik.jsonl] [AUTO|CPU|GPU|NPU]'
  exit 0
fi
mode=auto
case "${1:-}" in
  --native|--docker|--sudo-docker) mode=${1#--}; shift ;;
esac
[[ $# -le 5 ]] || exit 2

video=$(realpath -e -- "${1:-/srv/filmy/filmy_flat/3s.mp4}")
model_vehicles=$(realpath -e -- "${2:-$project/models/pojazdy-legion-n640-20261201_openvino_model/best.xml}")
model_lights=$(realpath -e -- "${3:-$project/models/lightbar-legion-n640-20261201_openvino_model/best.xml}")
target=$(realpath -m -- "${4:-$project/detekcje-dlstreamer.jsonl}")
device=${5:-AUTO}

case "$device" in AUTO|CPU|GPU|NPU) ;; *) printf 'Urządzenie musi być AUTO, CPU, GPU albo NPU.\n' >&2; exit 2;; esac
[[ -f "$video" && -f "$model_vehicles" && -f "${model_vehicles%.xml}.bin" && "$model_vehicles" == *.xml ]] || {
  printf 'Potrzebne są pliki MP4, pojazdy XML i BIN.\n' >&2
  exit 2
}
[[ -f "$model_lights" && -f "${model_lights%.xml}.bin" && "$model_lights" == *.xml ]] || {
  printf 'Potrzebne są pliki lightbar XML i BIN.\n' >&2
  exit 2
}
if [[ -e "$target" ]]; then
  printf 'Wybierz nową ścieżkę JSONL. Istnieje: %s\n' "$target" >&2
  exit 2
fi
mkdir -p -- "$(dirname -- "$target")"

if [[ "$mode" == native || "$mode" == auto ]]; then
  if [[ -r /opt/intel/dlstreamer/scripts/setup_dls_env.sh ]]; then
    source /opt/intel/dlstreamer/scripts/setup_dls_env.sh
  fi
  if gst-inspect-1.0 gvadetect >/dev/null 2>&1; then
    mode=native
  elif [[ "$mode" == native ]]; then
    printf 'Brakuje gvadetect w systemowym GStreamerze. Użyj --docker lub --sudo-docker.\n' >&2
    exit 1
  else
    mode=docker
  fi
fi

make_pipeline() {
  local input=$1 xml_veh=$2 xml_lgt=$3 output=$4
  pipeline=(
    gst-launch-1.0 -e
    filesrc "location=$input" '!' qtdemux name=demux
    demux.video_0 '!' queue '!' decodebin '!' videoconvert '!' video/x-raw,format=BGR
    '!' gvadetect "model=$xml_veh" "device=$device" threshold=0.45 inference-interval=2
    '!' gvatrack tracking-type=short-term-imageless
    '!' gvadetect "model=$xml_lgt" "device=$device" threshold=0.25 inference-region=roi-list
    '!' gvametaconvert add-empty-results=true
    '!' gvametapublish method=file file-format=json-lines "file-path=$output"
    '!' gvafpscounter '!' fakesink sync=false
  )
}

if [[ "$mode" == native ]]; then
  make_pipeline "$video" "$model_vehicles" "$model_lights" "$target"
  "${pipeline[@]}"
else
  docker_cmd=(docker)
  if [[ "$mode" == sudo-docker ]]; then
    docker_cmd=(sudo docker)
  fi
  if ! "${docker_cmd[@]}" info --format '{{.ServerVersion}}' >/dev/null; then
    printf 'Brak dostępu do Dockera. W zwykłym terminalu uruchom skrypt z --sudo-docker.\n' >&2
    exit 1
  fi
  device_options=()
  case "$device" in
    GPU) device_dir=/dev/dri; device_node=$(find "$device_dir" -maxdepth 1 -name 'renderD*' -print -quit) ;;
    NPU) device_dir=/dev/accel; device_node=$(find "$device_dir" -maxdepth 1 -name 'accel[0-9]*' -print -quit) ;;
  esac
  if [[ "$device" == GPU || "$device" == NPU ]]; then
    [[ -n "$device_node" ]] || { printf 'Brakuje urządzenia %s.\n' "$device" >&2; exit 1; }
    device_options=(--device "$device_dir" --group-add "$(stat -c '%g' -- "$device_node")")
  fi
  make_pipeline /input.mp4 "/veh/$(basename -- "$model_vehicles")" "/lgt/$(basename -- "$model_lights")" "/output/$(basename -- "$target")"
  "${docker_cmd[@]}" run --rm --user "$(id -u):$(id -g)" -e XDG_CACHE_HOME=/tmp \
    "${device_options[@]}" \
    -v "$video:/input.mp4:ro" \
    -v "$(dirname -- "$model_vehicles"):/veh:ro" \
    -v "$(dirname -- "$model_lights"):/lgt:ro" \
    -v "$(dirname -- "$target"):/output" \
    --entrypoint /bin/bash "${DLS_IMAGE:-intel/dlstreamer:latest}" \
    -c 'if [ -r /opt/intel/dlstreamer/scripts/setup_dls_env.sh ]; then source /opt/intel/dlstreamer/scripts/setup_dls_env.sh; fi; exec "$@"' dlstreamer "${pipeline[@]}"
fi

[[ -s "$target" ]] || { printf 'Brak zapisanych metadanych.\n' >&2; exit 1; }
printf 'Wynik: %s\n' "$target"