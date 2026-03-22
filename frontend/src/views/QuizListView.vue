<template>
  <div class="quiz-list-view">
    <h1>{{ $t('quiz.title') }}</h1>
    <p class="subtitle">{{ $t('quiz.subtitle') }}</p>

    <div v-if="loading" class="loading">{{ $t('common.loading') }}</div>
    <div v-else class="category-grid">
      <router-link
        v-for="cat in categories"
        :key="cat.slug"
        :to="`/quiz/${cat.slug}`"
        class="category-card"
      >
        <div class="card-icon">{{ cat.icon }}</div>
        <div class="card-body">
          <h3 class="card-title">{{ cat.title }}</h3>
          <p class="card-desc">{{ cat.description }}</p>
          <div class="card-footer">
            <span class="question-count">{{ $t('quiz.questions_count', { count: cat.question_count }) }}</span>
            <span class="start-btn">{{ $t('quiz.start') }} &rarr;</span>
          </div>
        </div>
      </router-link>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted, watch } from 'vue'
import { getQuizCategories } from '@/api'
import { useLocaleStore } from '@/stores/locale'
import type { QuizCategoryMeta } from '@/types'

const localeStore = useLocaleStore()
const categories = ref<QuizCategoryMeta[]>([])
const loading = ref(true)

async function loadData() {
  loading.value = true
  try {
    categories.value = await getQuizCategories(localeStore.currentLocale)
  } finally {
    loading.value = false
  }
}

onMounted(loadData)
watch(() => localeStore.currentLocale, loadData)
</script>

<style scoped>
.quiz-list-view {
  max-width: 1000px;
  margin: 0 auto;
  padding: 32px 24px;
}
h1 {
  font-size: 2em;
  margin-bottom: 8px;
}
.subtitle {
  color: var(--text-secondary);
  margin-bottom: 32px;
  font-size: 1.05em;
}
.category-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
  gap: 16px;
}
.category-card {
  display: flex;
  gap: 16px;
  padding: 20px;
  background: var(--bg-secondary);
  border-radius: var(--radius);
  border: 1px solid transparent;
  text-decoration: none;
  color: inherit;
  transition: all 0.2s ease;
}
.category-card:hover {
  border-color: var(--accent);
  transform: translateY(-2px);
}
.card-icon {
  font-size: 2em;
  flex-shrink: 0;
  width: 48px;
  text-align: center;
}
.card-body {
  flex: 1;
  min-width: 0;
}
.card-title {
  font-size: 1.1em;
  margin-bottom: 6px;
  color: var(--text-primary);
}
.card-desc {
  font-size: 0.85em;
  color: var(--text-secondary);
  line-height: 1.5;
  margin-bottom: 12px;
}
.card-footer {
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 0.85em;
}
.question-count {
  color: var(--text-muted);
}
.start-btn {
  color: var(--accent);
  font-weight: 600;
}
.loading {
  text-align: center;
  padding: 48px;
  color: var(--text-muted);
}
</style>
