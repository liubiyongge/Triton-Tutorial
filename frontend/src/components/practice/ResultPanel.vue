<template>
  <div class="result-panel">
    <div class="panel-tabs">
      <button :class="['tab', { active: activeTab === 'tests' }]" @click="activeTab = 'tests'">
        {{ $t('practice.test_cases') }}
        <span v-if="testSummary" :class="['tab-badge', testSummary.allPassed ? 'passed' : 'failed']">
          {{ testSummary.passedCount }}/{{ testSummary.total }}
        </span>
      </button>
      <button :class="['tab', { active: activeTab === 'output' }]" @click="activeTab = 'output'">
        {{ $t('practice.output') }}
      </button>
    </div>

    <div class="panel-body">
      <div v-if="isRunning" class="state-msg">
        <span class="spinner"></span>
        {{ $t('practice.status_running') }}
      </div>

      <div v-else-if="error" class="state-msg error-msg">
        {{ error }}
      </div>

      <template v-else-if="result">
        <div v-if="activeTab === 'tests' && result.test_results" class="test-results">
          <div
            v-if="testSummary?.allPassed"
            class="all-passed"
          >{{ $t('practice.all_passed') }}</div>
          <div
            v-for="tr in result.test_results"
            :key="tr.test_id"
            :class="['test-item', tr.passed ? 'passed' : 'failed']"
          >
            <div class="test-header">
              <span class="test-icon">{{ tr.passed ? '\u2713' : '\u2717' }}</span>
              <span class="test-name">{{ tr.name || `Test ${tr.test_id}` }}</span>
              <span class="test-time">{{ tr.time_ms.toFixed(1) }}ms</span>
            </div>
            <div v-if="tr.error" class="test-error">{{ tr.error }}</div>
          </div>
        </div>

        <div v-if="activeTab === 'output'" class="output-area">
          <pre v-if="result.stdout" class="stdout">{{ result.stdout }}</pre>
          <pre v-if="result.stderr" class="stderr">{{ result.stderr }}</pre>
          <div v-if="result.time_ms" class="exec-time">
            Execution time: {{ result.time_ms.toFixed(1) }}ms
          </div>
          <p v-if="!result.stdout && !result.stderr" class="muted">No output</p>
        </div>
      </template>

      <div v-else class="state-msg muted">
        {{ $t('practice.status_ready') }}
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, computed } from 'vue'
import type { ExecuteResponse } from '@/types'

const props = defineProps<{
  result: ExecuteResponse | null
  error: string | null
  isRunning: boolean
}>()

const activeTab = ref<'tests' | 'output'>('tests')

const testSummary = computed(() => {
  if (!props.result?.test_results) return null
  const total = props.result.test_results.length
  const passedCount = props.result.test_results.filter(t => t.passed).length
  return { total, passedCount, allPassed: passedCount === total }
})
</script>

<style scoped>
.result-panel {
  height: 100%;
  display: flex;
  flex-direction: column;
  background: var(--bg-secondary);
}

.panel-tabs {
  display: flex;
  border-bottom: 1px solid var(--border);
  flex-shrink: 0;
}

.tab {
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 8px 16px;
  font-size: 12px;
  font-weight: 500;
  color: var(--text-muted);
  background: none;
  border-bottom: 2px solid transparent;
  transition: all 0.2s;
}

.tab:hover { color: var(--text-primary); }
.tab.active { color: var(--accent); border-bottom-color: var(--accent); }

.tab-badge {
  font-size: 11px;
  padding: 1px 6px;
  border-radius: 8px;
  font-weight: 600;
}

.tab-badge.passed { background: var(--success-bg); color: var(--success); }
.tab-badge.failed { background: var(--error-bg); color: var(--error); }

.panel-body {
  flex: 1;
  overflow-y: auto;
  padding: 12px 16px;
}

.state-msg {
  display: flex;
  align-items: center;
  gap: 8px;
  color: var(--text-muted);
  font-size: 13px;
  padding: 8px 0;
}

.error-msg { color: var(--error); }
.muted { color: var(--text-muted); }

.spinner {
  width: 14px;
  height: 14px;
  border: 2px solid var(--border-light);
  border-top-color: var(--accent);
  border-radius: 50%;
  animation: spin 0.6s linear infinite;
}

@keyframes spin { to { transform: rotate(360deg); } }

.all-passed {
  padding: 10px 14px;
  background: var(--success-bg);
  color: var(--success);
  border-radius: var(--radius);
  font-weight: 600;
  font-size: 14px;
  margin-bottom: 12px;
}

.test-item {
  padding: 8px 12px;
  border-radius: var(--radius);
  margin-bottom: 6px;
}

.test-item.passed { background: var(--success-bg); }
.test-item.failed { background: var(--error-bg); }

.test-header {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 13px;
}

.test-icon { font-weight: 700; }
.test-item.passed .test-icon { color: var(--success); }
.test-item.failed .test-icon { color: var(--error); }

.test-name { flex: 1; font-weight: 500; }

.test-time {
  font-family: var(--font-mono);
  font-size: 11px;
  color: var(--text-muted);
}

.test-error {
  margin-top: 6px;
  font-family: var(--font-mono);
  font-size: 12px;
  color: var(--error);
  white-space: pre-wrap;
}

.output-area pre {
  font-size: 12px;
  white-space: pre-wrap;
  margin-bottom: 8px;
}

.stdout { background: none; padding: 0; color: var(--text-primary); }
.stderr { background: none; padding: 0; color: var(--error); }

.exec-time {
  font-family: var(--font-mono);
  font-size: 11px;
  color: var(--text-muted);
  margin-top: 8px;
}
</style>
