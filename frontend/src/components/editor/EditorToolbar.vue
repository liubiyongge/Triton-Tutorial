<template>
  <div class="toolbar">
    <div class="toolbar-left">
      <button class="btn btn-primary btn-sm" @click="$emit('run')" :disabled="isRunning">
        <span v-if="isRunning" class="spinner"></span>
        <span v-else class="play-icon">&#9654;</span>
        {{ isRunning ? $t('practice.status_running') : $t('practice.run') }}
      </button>
      <button class="btn btn-success btn-sm" @click="$emit('submit')" :disabled="isRunning">
        {{ $t('practice.submit') }}
      </button>
    </div>
    <div class="toolbar-right">
      <button class="btn btn-secondary btn-sm" @click="$emit('reset')">
        {{ $t('practice.reset') }}
      </button>
    </div>
  </div>
</template>

<script setup lang="ts">
defineProps<{
  isRunning: boolean
}>()

defineEmits<{
  run: []
  submit: []
  reset: []
}>()
</script>

<style scoped>
.toolbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 8px 12px;
  background: var(--bg-secondary);
  border-bottom: 1px solid var(--border);
  flex-shrink: 0;
}

.toolbar-left, .toolbar-right {
  display: flex;
  gap: 8px;
}

.btn-sm {
  padding: 5px 14px;
  font-size: 12px;
}

.play-icon {
  font-size: 10px;
}

.spinner {
  width: 12px;
  height: 12px;
  border: 2px solid rgba(255,255,255,0.3);
  border-top-color: white;
  border-radius: 50%;
  animation: spin 0.6s linear infinite;
}

@keyframes spin {
  to { transform: rotate(360deg); }
}
</style>
