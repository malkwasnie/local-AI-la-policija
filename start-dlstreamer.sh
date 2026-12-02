#!/usr/bin/env bash
set -eo pipefail

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  printf '%s\n' 'Użycie: bash start-dlstreamer.sh [--native|--docker|--sudo-docker] [MP4] [model.xml] [wynik.jsonl] [AUTO|CPU|GPU|NPU] [model-belki.xml]'
  exit 0
fi
mode=auto
case "${1:-}" in
  --native|--docker|--sudo-docker) mode=${1#--}; shift ;;
esac
[[ $# -le 5 ]] || exit 2
video=$(realpath -e -- "${1:-/srv/filmy/filmy_flat/3s.mp4}")
model=$(realpath -e -- "${2:-$project/model-demo_openvino_model/pojazdy-lightbar-demo.xml}")
target=$(realpath -m -- "${3:-$project/detekcje-dlstreamer.jsonl}")
device=${4:-CPU}
lightbar=
if [[ -n ${5:-} ]]; then
  lightbar=$(realpath -e -- "$5")
  [[ "$lightbar" == *.xml && -f "${lightbar%.xml}.bin" ]] || {
    printf 'Model belki wymaga pliku XML i odpowiadającego mu BIN.\n' >&2
    exit 2
  }
fi
case "$device" in AUTO|CPU|GPU|NPU) ;; *) printf 'Urządzenie musi być AUTO, CPU, GPU albo NPU.\n' >&2; exit 2;; esac
if [[ "$device" == AUTO ]]; then
  # AUTO w gvadetect liczy na CPU (w kontenerze nie widzi akceleratorów): NPU, gdy jest w systemie, inaczej CPU.
  if compgen -G '/dev/accel/accel[0-9]*' >/dev/null; then device=NPU; else device=CPU; fi
  printf 'Urządzenie AUTO: wybrano %s.\n' "$device" >&2
fi
[[ -f "$video" && -f "$model" && -f "${model%.xml}.bin" && "$model" == *.xml ]] || {
  printf 'Potrzebne są pliki MP4, XML i odpowiadający mu BIN.\n' >&2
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
  local input=$1 xml=$2 output=$3 lightbar_xml=${4:-}
  local second=()
  if [[ -n "$lightbar_xml" ]]; then
    second=('!' gvadetect "model=$lightbar_xml" "device=$device" threshold=0.1 model-instance-id=belka)
  fi
  pipeline=(
    gst-launch-1.0 -e
    filesrc "location=$input" '!' qtdemux name=demux
    demux.video_0 '!' queue '!' decodebin '!' videoconvert '!' video/x-raw,format=BGR
    '!' gvadetect "model=$xml" "device=$device" threshold=0.1 model-instance-id=pojazdy
    "${second[@]}"
    '!' gvatrack
    '!' gvametaconvert add-empty-results=true
    '!' gvametapublish method=file file-format=json-lines "file-path=$output"
    '!' gvafpscounter '!' fakesink sync=false
  )
}

if [[ "$mode" == native ]]; then
  make_pipeline "$video" "$model" "$target" "$lightbar"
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
  lightbar_options=()
  lightbar_in=
  if [[ -n "$lightbar" ]]; then
    lightbar_options=(-v "$(dirname -- "$lightbar"):/model-belka:ro")
    lightbar_in="/model-belka/$(basename -- "$lightbar")"
  fi
  make_pipeline /input.mp4 "/model/$(basename -- "$model")" "/output/$(basename -- "$target")" "$lightbar_in"
  "${docker_cmd[@]}" run --rm --user "$(id -u):$(id -g)" -e XDG_CACHE_HOME=/tmp \
    "${device_options[@]}" \
    -v "$video:/input.mp4:ro" -v "$(dirname -- "$model"):/model:ro" \
    -v "$(dirname -- "$target"):/output" "${lightbar_options[@]}" \
    --entrypoint /bin/bash "${DLS_IMAGE:-intel/dlstreamer:latest}" \
    -c 'if [ -r /opt/intel/dlstreamer/scripts/setup_dls_env.sh ]; then source /opt/intel/dlstreamer/scripts/setup_dls_env.sh; fi; exec "$@"' dlstreamer "${pipeline[@]}"
fi

[[ -s "$target" ]] || { printf 'Brak zapisanych metadanych.\n' >&2; exit 1; }
printf 'Wynik: %s\n' "$target"
