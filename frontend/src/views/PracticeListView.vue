<template>
  <div class="practice-list">
    <div class="page-header">
      <h1>{{ $t('practice.title') }}</h1>
    </div>
    <table class="problem-table">
      <thead>
        <tr>
          <th class="col-num">#</th>
          <th class="col-title">Title</th>
          <th class="col-diff">{{ $t('practice.difficulty') }}</th>
          <th class="col-tags">Tags</th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="p in problems" :key="p.slug" @click="$router.push(`/practice/${p.slug}`)" class="problem-row">
          <td class="col-num">{{ p.order }}</td>
          <td class="col-title">
            <router-link :to="`/practice/${p.slug}`">{{ p.title }}</router-link>
          </td>
          <td class="col-diff">
            <span :class="['badge', `badge-${p.difficulty}`]">
              {{ $t(`practice.${p.difficulty}`) }}
            </span>
          </td>
          <td class="col-tags">
            <span v-for="tag in p.tags" :key="tag" class="tag">{{ tag }}</span>
          </td>
        </tr>
      </tbody>
    </table>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted, watch } from 'vue'
import { useLocaleStore } from '@/stores/locale'
import { getProblems } from '@/api'
import type { ProblemMeta } from '@/types'

const localeStore = useLocaleStore()
const problems = ref<ProblemMeta[]>([])

async function load() {
  problems.value = await getProblems(localeStore.currentLocale)
}

onMounted(load)
watch(() => localeStore.currentLocale, load)
</script>

<style scoped>
.practice-list {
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

.problem-table {
  width: 100%;
  border-collapse: collapse;
}

.problem-table th {
  text-align: left;
  padding: 12px 16px;
  font-size: 12px;
  font-weight: 600;
  text-transform: uppercase;
  color: var(--text-muted);
  border-bottom: 1px solid var(--border);
}

.problem-row {
  cursor: pointer;
  transition: background 0.2s;
}

.problem-row:hover {
  background: var(--bg-hover);
}

.problem-row td {
  padding: 14px 16px;
  border-bottom: 1px solid var(--border);
}

.col-num {
  width: 50px;
  font-family: var(--font-mono);
  color: var(--text-muted);
  font-size: 13px;
}

.col-title a {
  color: var(--text-primary);
  font-weight: 500;
}

.col-title a:hover {
  color: var(--accent);
}

.col-diff {
  width: 100px;
}

.col-tags {
  display: flex;
  gap: 6px;
  flex-wrap: wrap;
}

.tag {
  font-size: 11px;
  padding: 2px 8px;
  background: var(--bg-tertiary);
  border-radius: 10px;
  color: var(--text-muted);
}
</style>
