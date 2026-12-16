#!/usr/bin/env bash
set -euo pipefail

region=${1:-us}
if [[ ! "$region" =~ ^[a-z0-9-]+$ ]]; then
  echo "usage: $0 [us|<geofabrik-us-state-slug>]" >&2
  exit 2
fi

db=${VOICE_PLACES_DB:-"$PWD/data/places.sqlite"}
mkdir -p "$(dirname "$db")"
helper="$(dirname "$0")/../patches/places_schedule.py"
if [[ ! -f "$helper" ]]; then
  echo "places_import: quiet-window helper is missing: $helper" >&2
  exit 1
fi
python3 "$helper"
exec 9>"${db}.import.lock"
if ! flock -n 9; then
  echo "places_import: another import is already running for $db" >&2
  exit 1
fi
find "$(dirname "$db")" -maxdepth 1 -type f -name ".$(basename "$db").*.building" -mmin +1440 -delete
if [[ -n ${VOICE_PLACES_PBF_URL:-} ]]; then
  base_url=$VOICE_PLACES_PBF_URL
elif [[ "$region" == us ]]; then
  base_url="https://download.geofabrik.de/north-america/us-latest.osm.pbf"
else
  base_url="https://download.geofabrik.de/north-america/us/${region}-latest.osm.pbf"
fi
cache_root=${XDG_CACHE_HOME:-"$HOME/.cache"}/patchbay-places
mkdir -p "$cache_root"
work=$(mktemp -d "$cache_root/import.XXXXXX")
cleanup() { rm -rf -- "$work"; }
trap cleanup EXIT

pbf="$work/${region}-latest.osm.pbf"
filtered="$work/places.osm.pbf"
seq="$work/places.geojsonseq"
curl_timeout=${VOICE_PLACES_CURL_MAX_TIME:-1800}
curl_speed_limit=${VOICE_PLACES_CURL_SPEED_LIMIT:-1024}
curl_speed_time=${VOICE_PLACES_CURL_SPEED_TIME:-60}
curl_limits=(--max-time "$curl_timeout" --speed-limit "$curl_speed_limit" --speed-time "$curl_speed_time")

curl --fail --location --retry 3 "${curl_limits[@]}" --output "$pbf" "$base_url"
curl --fail --location --retry 3 "${curl_limits[@]}" --output "$pbf.md5" "$base_url.md5"
(cd "$work" && md5sum --check "$(basename "$pbf").md5")

osmium tags-filter "$pbf" -o "$filtered" --overwrite \
  nwr/shop=* \
  nwr/amenity=restaurant,fast_food,cafe,bar,pub,fuel,charging_station,pharmacy,bank,atm,toilets,post_office,library,cinema,theatre,hospital,clinic,doctors,dentist,veterinary,police,car_wash,car_rental,marketplace,ice_cream \
  nwr/tourism=hotel,motel,guest_house,hostel,attraction,museum,viewpoint,zoo,theme_park,gallery,camp_site \
  nwr/leisure=park,playground,fitness_centre,sports_centre \
  nwr/place=city,town,village,hamlet,suburb,neighbourhood
osmium export "$filtered" -f geojsonseq -o "$seq" --overwrite \
  --index-type=sparse_file_array --add-unique-id=type_id

last_modified=$(curl --fail --silent --show-error --head "${curl_limits[@]}" "$base_url" | awk 'BEGIN{IGNORECASE=1} /^Last-Modified:/ {sub(/^[^:]*:[[:space:]]*/, ""); sub(/\\r$/, ""); print; exit}')
if [[ -n "$last_modified" ]]; then
  pbf_date=$(date -u -d "$last_modified" +%F)
else
  pbf_date=$(osmium fileinfo -e -g header.option.osmosis_replication_timestamp "$pbf" 2>/dev/null | cut -c1-10 || true)
fi
if [[ ! "$pbf_date" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]]; then
  echo "places_import: unable to determine PBF date from Last-Modified or PBF header" >&2
  exit 1
fi
python3 "$(dirname "$0")/places_load.py" "$seq" "$db" --pbf-date "$pbf_date"
