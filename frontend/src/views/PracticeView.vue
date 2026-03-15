<template>
  <div class="practice-view" v-if="problem">
    <Splitpanes class="default-theme">
      <Pane :size="35" :min-size="20">
        <div class="left-panel">
          <div class="panel-tabs">
            <button
              :class="['tab', { active: leftTab === 'description' }]"
              @click="leftTab = 'description'"
            >{{ $t('practice.description') }}</button>
            <button
              :class="['tab', { active: leftTab === 'solution' }]"
              @click="loadSolution"
            >{{ $t('practice.solution') }}</button>
          </div>
          <div class="panel-content">
            <div v-if="leftTab === 'description'" class="description-content">
              <div class="problem-header">
                <h2>{{ problem.meta.title }}</h2>
                <span :class="['badge', `badge-${problem.meta.difficulty}`]">
                  {{ $t(`practice.${problem.meta.difficulty}`) }}
                </span>
              </div>
              <MarkdownRenderer :content="problem.description" />
              <div v-if="problem.test_cases.length" class="test-preview">
                <h4>{{ $t('practice.test_cases') }}</h4>
                <div v-for="(tc, i) in problem.test_cases" :key="i" class="test-case-item">
                  <strong>{{ tc.name }}</strong>
                  <code>{{ tc.input_summary }}</code>
                </div>
              </div>
            </div>
            <div v-else class="solution-content">
              <div v-if="solutionCode">
                <button class="btn btn-secondary btn-sm load-solution-btn" @click="loadSolutionToEditor">
                  Load into Editor
                </button>
                <pre><code>{{ solutionCode }}</code></pre>
              </div>
              <p v-else class="muted">{{ $t('common.loading') }}</p>
            </div>
          </div>
        </div>
      </Pane>
      <Pane :size="65" :min-size="30">
        <Splitpanes horizontal>
          <Pane :size="60" :min-size="20">
            <div class="editor-panel">
              <EditorToolbar
                :is-running="executionStore.isRunning"
                @run="handleRun"
                @submit="handleSubmit"
                @reset="handleReset"
              />
              <div class="editor-container">
                <CodeEditor v-model="code" />
              </div>
            </div>
          </Pane>
          <Pane :size="40" :min-size="15">
            <ResultPanel
              :result="executionStore.result"
              :error="executionStore.error"
              :is-running="executionStore.isRunning"
            />
          </Pane>
        </Splitpanes>
      </Pane>
    </Splitpanes>
  </div>
  <div v-else class="loading">{{ $t('common.loading') }}</div>
</template>

<script setup lang="ts">
import { ref, computed, onMounted, watch } from 'vue'
import { useRoute } from 'vue-router'
import { Splitpanes, Pane } from 'splitpanes'
import 'splitpanes/dist/splitpanes.css'
import { useLocaleStore } from '@/stores/locale'
import { useExecutionStore } from '@/stores/execution'
import { getProblem, getProblemSolution } from '@/api'
import type { ProblemDetail } from '@/types'
import MarkdownRenderer from '@/components/tutorial/MarkdownRenderer.vue'
import CodeEditor from '@/components/editor/CodeEditor.vue'
import EditorToolbar from '@/components/editor/EditorToolbar.vue'
import ResultPanel from '@/components/practice/ResultPanel.vue'

const route = useRoute()
const localeStore = useLocaleStore()
const executionStore = useExecutionStore()

const slug = computed(() => route.params.slug as string)
const problem = ref<ProblemDetail | null>(null)
const code = ref('')
const templateCode = ref('')
const leftTab = ref<'description' | 'solution'>('description')
const solutionCode = ref<string | null>(null)

async function load() {
  const detail = await getProblem(slug.value, localeStore.currentLocale)
  problem.value = detail
  code.value = detail.template_code
  templateCode.value = detail.template_code
  solutionCode.value = null
  leftTab.value = 'description'
  executionStore.reset()
}

async function loadSolution() {
  leftTab.value = 'solution'
  if (!solutionCode.value) {
    solutionCode.value = await getProblemSolution(slug.value)
  }
}

async function handleRun() {
  await executionStore.run(code.value)
}

async function handleSubmit() {
  await executionStore.submit(code.value, slug.value)
}

function handleReset() {
  code.value = templateCode.value
  executionStore.reset()
}

function loadSolutionToEditor() {
  if (solutionCode.value) {
    code.value = solutionCode.value
    leftTab.value = 'description'
  }
}

onMounted(load)
watch([slug, () => localeStore.currentLocale], load)
</script>

<style scoped>
.practice-view {
  height: 100%;
}

.left-panel {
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
  padding: 10px 20px;
  font-size: 13px;
  font-weight: 500;
  color: var(--text-muted);
  background: none;
  border-bottom: 2px solid transparent;
  transition: all 0.2s;
}

.tab:hover {
  color: var(--text-primary);
}

.tab.active {
  color: var(--accent);
  border-bottom-color: var(--accent);
}

.panel-content {
  flex: 1;
  overflow-y: auto;
  padding: 24px;
}

.problem-header {
  display: flex;
  align-items: center;
  gap: 12px;
  margin-bottom: 20px;
}

.problem-header h2 {
  font-size: 20px;
  font-weight: 600;
}

.test-preview {
  margin-top: 24px;
  padding-top: 16px;
  border-top: 1px solid var(--border);
}

.test-preview h4 {
  font-size: 14px;
  margin-bottom: 12px;
  color: var(--text-secondary);
}

.test-case-item {
  display: flex;
  flex-direction: column;
  gap: 4px;
  padding: 8px 12px;
  margin-bottom: 8px;
  background: var(--bg-tertiary);
  border-radius: var(--radius);
  font-size: 13px;
}

.test-case-item strong {
  font-size: 12px;
  color: var(--text-secondary);
}

.solution-content pre {
  font-size: 13px;
  white-space: pre-wrap;
}

.load-solution-btn {
  margin-bottom: 12px;
  padding: 5px 14px;
  font-size: 12px;
}

.muted {
  color: var(--text-muted);
}

.editor-panel {
  height: 100%;
  display: flex;
  flex-direction: column;
  background: var(--bg-primary);
}

.editor-container {
  flex: 1;
  overflow: hidden;
}

.loading {
  display: flex;
  align-items: center;
  justify-content: center;
  height: 100%;
  color: var(--text-muted);
}
</style>
