<template>
  <div class="tutorial-view" v-if="tutorial">
    <aside class="sidebar">
      <nav class="toc">
        <router-link
          v-for="t in allTutorials"
          :key="t.slug"
          :to="`/tutorials/${t.slug}`"
          :class="['toc-item', { active: t.slug === slug }]"
        >
          <span class="toc-num">{{ String(t.order).padStart(2, '0') }}</span>
          <span class="toc-title">{{ t.title }}</span>
        </router-link>
      </nav>
    </aside>
    <div class="content-area">
      <div class="content-scroll">
        <MarkdownRenderer :content="tutorial.content" @run-code="handleRunCode" />
        <div class="nav-buttons">
          <router-link
            v-if="prevTutorial"
            :to="`/tutorials/${prevTutorial.slug}`"
            class="btn btn-secondary"
          >
            &larr; {{ $t('tutorial.prev') }}
          </router-link>
          <span v-else></span>
          <router-link
            v-if="nextTutorial"
            :to="`/tutorials/${nextTutorial.slug}`"
            class="btn btn-primary"
          >
            {{ $t('tutorial.next') }} &rarr;
          </router-link>
        </div>
      </div>

      <div v-if="activeCode !== null" class="inline-editor">
        <div class="editor-header">
          <span>Interactive Code</span>
          <div class="editor-actions">
            <button class="btn btn-primary btn-sm" @click="runInlineCode" :disabled="executionStore.isRunning">
              {{ executionStore.isRunning ? $t('tutorial.running') : $t('tutorial.try_code') }}
            </button>
            <button class="btn btn-secondary btn-sm" @click="activeCode = null">Close</button>
          </div>
        </div>
        <div class="editor-wrapper">
          <CodeEditor v-model="activeCode" :height="250" />
        </div>
        <div v-if="executionStore.result || executionStore.error" class="inline-result">
          <div v-if="executionStore.error" class="result-error">{{ executionStore.error }}</div>
          <template v-else-if="executionStore.result">
            <pre v-if="executionStore.result.stdout" class="result-stdout">{{ executionStore.result.stdout }}</pre>
            <pre v-if="executionStore.result.stderr" class="result-stderr">{{ executionStore.result.stderr }}</pre>
          </template>
        </div>
      </div>
    </div>
  </div>
  <div v-else class="loading">{{ $t('common.loading') }}</div>
</template>

<script setup lang="ts">
import { ref, computed, onMounted, watch } from 'vue'
import { useRoute } from 'vue-router'
import { useLocaleStore } from '@/stores/locale'
import { useExecutionStore } from '@/stores/execution'
import { useUserStore } from '@/stores/user'
import { getTutorials, getTutorial } from '@/api'
import type { TutorialMeta, TutorialDetail } from '@/types'
import MarkdownRenderer from '@/components/tutorial/MarkdownRenderer.vue'
import CodeEditor from '@/components/editor/CodeEditor.vue'

const route = useRoute()
const localeStore = useLocaleStore()
const executionStore = useExecutionStore()
const userStore = useUserStore()

const slug = computed(() => route.params.slug as string)
const allTutorials = ref<TutorialMeta[]>([])
const tutorial = ref<TutorialDetail | null>(null)
const activeCode = ref<string | null>(null)

const currentIndex = computed(() => allTutorials.value.findIndex(t => t.slug === slug.value))
const prevTutorial = computed(() => currentIndex.value > 0 ? allTutorials.value[currentIndex.value - 1] : null)
const nextTutorial = computed(() => currentIndex.value < allTutorials.value.length - 1 ? allTutorials.value[currentIndex.value + 1] : null)

async function load() {
  const lang = localeStore.currentLocale
  const [list, detail] = await Promise.all([
    getTutorials(lang),
    getTutorial(slug.value, lang)
  ])
  allTutorials.value = list
  tutorial.value = detail
  activeCode.value = null
  executionStore.reset()
  userStore.recordTutorialView(slug.value)
}

function handleRunCode(code: string) {
  activeCode.value = code
  executionStore.reset()
}

async function runInlineCode() {
  if (activeCode.value) {
    await executionStore.run(activeCode.value)
  }
}

onMounted(load)
watch([slug, () => localeStore.currentLocale], load)
</script>

<style scoped>
.tutorial-view {
  display: flex;
  height: 100%;
}

.sidebar {
  width: var(--sidebar-width);
  min-width: var(--sidebar-width);
  border-right: 1px solid var(--border);
  background: var(--bg-secondary);
  overflow-y: auto;
  padding: 16px 0;
}

.toc-item {
  display: flex;
  align-items: baseline;
  gap: 10px;
  padding: 10px 20px;
  color: var(--text-secondary);
  font-size: 13px;
  transition: all 0.2s;
}

.toc-item:hover {
  color: var(--text-primary);
  background: var(--bg-hover);
}

.toc-item.active {
  color: var(--accent);
  background: var(--accent-light);
  border-right: 2px solid var(--accent);
}

.toc-num {
  font-family: var(--font-mono);
  font-size: 11px;
  color: var(--text-muted);
  min-width: 20px;
}

.toc-item.active .toc-num {
  color: var(--accent);
}

.content-area {
  flex: 1;
  display: flex;
  flex-direction: column;
  overflow: hidden;
}

.content-scroll {
  flex: 1;
  overflow-y: auto;
  padding: 40px 60px;
  max-width: 860px;
}

.nav-buttons {
  display: flex;
  justify-content: space-between;
  margin-top: 48px;
  padding-top: 24px;
  border-top: 1px solid var(--border);
}

.inline-editor {
  border-top: 1px solid var(--border);
  background: var(--bg-secondary);
}

.editor-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 8px 16px;
  font-size: 13px;
  font-weight: 500;
  border-bottom: 1px solid var(--border);
}

.editor-actions {
  display: flex;
  gap: 8px;
}

.btn-sm {
  padding: 4px 12px;
  font-size: 12px;
}

.editor-wrapper {
  height: 250px;
}

.inline-result {
  padding: 12px 16px;
  border-top: 1px solid var(--border);
  max-height: 150px;
  overflow-y: auto;
}

.result-stdout {
  font-size: 12px;
  background: none;
  padding: 0;
  margin: 0;
  white-space: pre-wrap;
}

.result-stderr {
  font-size: 12px;
  background: none;
  padding: 0;
  margin: 0;
  white-space: pre-wrap;
  color: var(--error);
}

.result-error {
  color: var(--error);
  font-size: 13px;
}

.loading {
  display: flex;
  align-items: center;
  justify-content: center;
  height: 100%;
  color: var(--text-muted);
}
</style>
