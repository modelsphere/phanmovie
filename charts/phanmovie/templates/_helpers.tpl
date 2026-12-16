{{/* Keep release-derived pool and Service names stable across upgrades. */}}
{{- define "phanmovie.name" -}}
{{- $name := .Release.Name -}}
{{- if and (le (len $name) 30) (regexMatch "^[a-z][a-z0-9-]*$" $name) -}}
{{- $name -}}
{{- else -}}
{{- printf "pm-%s-%s" (replace "." "-" $name | trunc 18 | trimSuffix "-") (sha256sum $name | trunc 8) -}}
{{- end -}}
{{- end -}}

{{- define "phanmovie.poolName" -}}
{{ printf "%s-%s" (include "phanmovie.name" .root) (.pool | replace "_" "-") }}
{{- end -}}

{{- define "phanmovie.selector" -}}
app.kubernetes.io/name: phanmovie
app.kubernetes.io/instance: {{ .root.Release.Name | quote }}
app.kubernetes.io/component: {{ .component }}
{{- with .pool }}
phanmovie.io/pool: {{ . | quote }}
{{- end }}
{{- end -}}

{{/* Older values files used a replica count, with zero disabling the pool. */}}
{{- define "phanmovie.enabledPools" -}}
{{- $enabled := dict -}}
{{- range $name, $pool := .Values.pools -}}
{{- if kindIs "map" $pool -}}
{{/* --reuse-values may supply scalar defaults from the previous chart. */}}
{{- $pool = mergeOverwrite (dict "enabled" true "replicaCount" 1) $pool -}}
{{- else -}}
{{- $pool = dict "enabled" (gt (int $pool) 0) "replicaCount" $pool -}}
{{- end -}}
{{- if $pool.enabled -}}
{{- $_ := set $enabled $name $pool -}}
{{- end -}}
{{- end -}}
{{- if not $enabled -}}{{ fail "at least one workflow in pools must be enabled" }}{{- end -}}
{{- $enabled | toJson -}}
{{- end -}}

{{- define "phanmovie.routes" -}}
{{- $routes := dict -}}
{{- range $pool, $_ := include "phanmovie.enabledPools" . | fromJson -}}
{{- $name := include "phanmovie.poolName" (dict "root" $ "pool" $pool) -}}
{{- $_ := set $routes $pool (list (printf "http://%s:8000" $name)) -}}
{{- end -}}
{{- $routes | toJson -}}
{{- end -}}

{{- define "phanmovie.workflowDefaults" -}}
- name: PHANMOVIE_REFERENCE_WORKFLOW
  value: {{ .Values.runtime.referenceWorkflow | quote }}
{{- end -}}

{{- define "phanmovie.runtimeEnv" -}}
{{- $v := .root.Values -}}
{{- $secret := $v.runtime.existingSecret | default (printf "%s-runtime" (include "phanmovie.name" .root)) -}}
{{ include "phanmovie.workflowDefaults" .root }}
{{- if ne (dig "accessLog" "mode" "legacy" $v.AsMap) "legacy" }}
- name: PHANMOVIE_ACCESS_LOG_POD_NAME
  valueFrom: {fieldRef: {fieldPath: metadata.name}}
- name: PHANMOVIE_ACCESS_LOG_POD_UID
  valueFrom: {fieldRef: {fieldPath: metadata.uid}}
{{- end }}
- name: PHANMOVIE_DATABASE_URL
  valueFrom:
    secretKeyRef: {name: {{ $secret | quote }}, key: PHANMOVIE_DATABASE_URL}
- name: PHANMOVIE_INTERNAL_TOKEN
  valueFrom:
    secretKeyRef: {name: {{ $secret | quote }}, key: PHANMOVIE_INTERNAL_TOKEN}
- name: PHANMOVIE_POOL
  value: {{ .pool | quote }}
- name: PHANMOVIE_RECIPE_REVISION
  # Older containers read this at startup during the rolling upgrade.
  value: {{ $v.runtime.recipeRevision | default "phanmovie-0.0.1" | quote }}
- name: PHANMOVIE_OUTPUT_DIR
  value: {{ $v.sharedStorage.mountPath | quote }}
- name: PHANMOVIE_MODEL_ROOT
  value: {{ printf "%s/%s" .models.mountPath .models.root | clean | quote }}
- name: PHANMOVIE_MSR_LORA
  value: {{ printf "%s/%s" .models.mountPath .models.msrLora | clean | quote }}
- name: PHANMOVIE_EXECUTION_MODE
  value: dual_gpu_shared_dev
- name: PHANMOVIE_GPU_IDS
  value: "0,1"
- name: PHANMOVIE_DRAIN_SECONDS
  value: {{ .drainSeconds | quote }}
{{- $hasRetentionOverride := false }}
{{- range $v.runtime.extraEnv }}
{{- if eq .name "PHANMOVIE_RETENTION_HOURS" }}{{- $hasRetentionOverride = true }}{{- end }}
{{- end }}
{{- if not $hasRetentionOverride }}
- name: PHANMOVIE_RETENTION_HOURS
  value: {{ $v.runtime.retentionHours | default 24 | quote }}
{{- end }}
{{- $serverEnhancer := $v.server.enhancerEnv | default dict }}
{{- range $v.runtime.extraEnv }}
{{- if not (hasKey $serverEnhancer .name) }}
{{ toYaml (list .) }}
{{- end }}
{{- end }}
{{- end -}}

{{- define "phanmovie.mounts" -}}
- {name: output, mountPath: {{ .root.Values.sharedStorage.mountPath | quote }}}
- {name: models, mountPath: {{ .models.mountPath | quote }}, readOnly: true}
{{- end -}}
