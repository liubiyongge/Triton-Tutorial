<template>
  <div class="tutorial-list">
    <div class="page-header">
      <h1>{{ $t('tutorial.title') }}</h1>
    </div>
    <div class="tutorials-grid">
      <router-link
        v-for="t in tutorials"
        :key="t.slug"
        :to="`/tutorials/${t.slug}`"
        class="tutorial-card"
      >
        <div class="card-number">{{ String(t.order).padStart(2, '0') }}</div>
        <h3 class="card-title">{{ t.title }}</h3>
        <p class="card-desc">{{ t.summary }}</p>
        <div class="card-tags">
          <span v-for="tag in t.tags" :key="tag" class="tag">{{ tag }}</span>
        </div>
      </router-link>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted, watch } from 'vue'
import { useLocaleStore } from '@/stores/locale'
import { getTutorials } from '@/api'
import type { TutorialMeta } from '@/types'

const localeStore = useLocaleStore()
const tutorials = ref<TutorialMeta[]>([])

async function load() {
  tutorials.value = await getTutorials(localeStore.currentLocale)
}

onMounted(load)
watch(() => localeStore.currentLocale, load)
</script>

<style scoped>
.tutorial-list {
  padding: 48px;
  max-width: 1000px;
  margin: 0 auto;
  height: 100%;
  overflow-y: auto;
}

.page-header {
  margin-bottom: 32px;
}

.page-header h1 {
  font-size: 28px;
  font-weight: 700;
}

.tutorials-grid {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.tutorial-card {
  display: block;
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  padding: 24px;
  color: var(--text-primary);
  transition: all 0.2s;
}

.tutorial-card:hover {
  border-color: var(--accent);
  background: var(--bg-hover);
}

.card-number {
  font-family: var(--font-mono);
  font-size: 12px;
  color: var(--accent);
  margin-bottom: 6px;
}

.card-title {
  font-size: 18px;
  font-weight: 600;
  margin-bottom: 6px;
}

.card-desc {
  color: var(--text-secondary);
  font-size: 14px;
  margin-bottom: 12px;
}

.card-tags {
  display: flex;
  gap: 6px;
}

.tag {
  font-size: 11px;
  padding: 2px 8px;
  background: var(--bg-tertiary);
  border-radius: 10px;
  color: var(--text-muted);
}
</style>
