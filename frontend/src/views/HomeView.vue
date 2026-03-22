<template>
  <div class="home">
    <section class="hero">
      <div class="hero-content">
        <h1 class="hero-title">{{ $t('home.hero_title') }}</h1>
        <p class="hero-subtitle">{{ $t('home.hero_subtitle') }}</p>
        <div class="hero-actions">
          <router-link to="/tutorials" class="btn btn-primary btn-lg">
            {{ $t('home.start_learning') }}
          </router-link>
          <router-link to="/practice" class="btn btn-secondary btn-lg">
            {{ $t('home.try_practice') }}
          </router-link>
        </div>
      </div>
      <div class="hero-visual">
        <pre class="hero-code"><code><span class="kw">import</span> triton
<span class="kw">import</span> triton.language <span class="kw">as</span> tl

<span class="dec">@triton.jit</span>
<span class="kw">def</span> <span class="fn">add_kernel</span>(x_ptr, y_ptr, out_ptr, n,
              <span class="param">BLOCK</span>: tl.constexpr):
    pid = tl.program_id(<span class="num">0</span>)
    offs = pid * BLOCK + tl.arange(<span class="num">0</span>, BLOCK)
    mask = offs &lt; n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)</code></pre>
      </div>
    </section>

    <section class="section">
      <div class="section-header">
        <h2>{{ $t('home.tutorials_section') }}</h2>
        <router-link to="/tutorials" class="view-all">{{ $t('home.view_all') }} &rarr;</router-link>
      </div>
      <div class="card-grid">
        <router-link
          v-for="t in tutorials"
          :key="t.slug"
          :to="`/tutorials/${t.slug}`"
          class="card"
        >
          <div class="card-order">{{ String(t.order).padStart(2, '0') }}</div>
          <h3 class="card-title">{{ t.title }}</h3>
          <p class="card-summary">{{ t.summary }}</p>
          <div class="card-tags">
            <span v-for="tag in t.tags" :key="tag" class="tag">{{ tag }}</span>
          </div>
        </router-link>
      </div>
    </section>

    <section class="section">
      <div class="section-header">
        <h2>{{ $t('home.practice_section') }}</h2>
        <router-link to="/practice" class="view-all">{{ $t('home.view_all') }} &rarr;</router-link>
      </div>
      <div class="card-grid">
        <router-link
          v-for="p in problems"
          :key="p.slug"
          :to="`/practice/${p.slug}`"
          class="card"
        >
          <div class="card-head">
            <span :class="['badge', `badge-${p.difficulty}`]">
              {{ $t(`practice.${p.difficulty}`) }}
            </span>
          </div>
          <h3 class="card-title">{{ p.title }}</h3>
          <div class="card-tags">
            <span v-for="tag in p.tags" :key="tag" class="tag">{{ tag }}</span>
          </div>
        </router-link>
      </div>
    </section>
    <section class="section">
      <div class="section-header">
        <h2>{{ $t('home.quiz_section') }}</h2>
        <router-link to="/quiz" class="view-all">{{ $t('home.view_all') }} &rarr;</router-link>
      </div>
      <div class="card-grid">
        <router-link
          v-for="c in categories"
          :key="c.slug"
          :to="`/quiz/${c.slug}`"
          class="card"
        >
          <div class="card-order">{{ c.icon }}</div>
          <h3 class="card-title">{{ c.title }}</h3>
          <p class="card-summary">{{ c.description }}</p>
          <div class="card-tags">
            <span class="tag">{{ $t('quiz.questions_count', { count: c.question_count }) }}</span>
          </div>
        </router-link>
      </div>
    </section>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted, watch } from 'vue'
import { useLocaleStore } from '@/stores/locale'
import { getTutorials, getProblems, getQuizCategories } from '@/api'
import type { TutorialMeta, ProblemMeta, QuizCategoryMeta } from '@/types'

const localeStore = useLocaleStore()
const tutorials = ref<TutorialMeta[]>([])
const problems = ref<ProblemMeta[]>([])
const categories = ref<QuizCategoryMeta[]>([])

async function loadData() {
  const lang = localeStore.currentLocale
  const [t, p, c] = await Promise.all([getTutorials(lang), getProblems(lang), getQuizCategories(lang)])
  tutorials.value = t.slice(0, 6)
  problems.value = p.slice(0, 6)
  categories.value = c.slice(0, 6)
}

onMounted(loadData)
watch(() => localeStore.currentLocale, loadData)
</script>

<style scoped>
.home {
  overflow-y: auto;
  height: 100%;
}

.hero {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 60px;
  padding: 80px 48px;
  background: linear-gradient(135deg, var(--bg-secondary) 0%, var(--bg-tertiary) 100%);
  border-bottom: 1px solid var(--border);
}

.hero-content {
  max-width: 480px;
}

.hero-title {
  font-size: 36px;
  font-weight: 700;
  line-height: 1.2;
  margin-bottom: 16px;
  background: linear-gradient(135deg, var(--accent) 0%, #a78bfa 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
}

.hero-subtitle {
  color: var(--text-secondary);
  font-size: 16px;
  line-height: 1.6;
  margin-bottom: 32px;
}

.hero-actions {
  display: flex;
  gap: 12px;
}

.btn-lg {
  padding: 12px 28px;
  font-size: 15px;
}

.hero-visual {
  flex-shrink: 0;
}

.hero-code {
  background: var(--bg-primary);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  padding: 24px;
  font-size: 13px;
  line-height: 1.6;
  max-width: 480px;
}

.hero-code .kw { color: #c792ea; }
.hero-code .dec { color: #82aaff; }
.hero-code .fn { color: #82aaff; }
.hero-code .param { color: #ffcb6b; }
.hero-code .num { color: #f78c6c; }

.section {
  padding: 48px;
  max-width: 1200px;
  margin: 0 auto;
}

.section-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 24px;
}

.section-header h2 {
  font-size: 22px;
  font-weight: 600;
}

.view-all {
  font-size: 14px;
  color: var(--accent);
}

.card-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
  gap: 16px;
}

.card {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  padding: 24px;
  transition: all 0.2s;
  color: var(--text-primary);
}

.card:hover {
  border-color: var(--accent);
  background: var(--bg-hover);
  transform: translateY(-2px);
}

.card-order {
  font-family: var(--font-mono);
  font-size: 12px;
  color: var(--accent);
  margin-bottom: 8px;
}

.card-head {
  margin-bottom: 8px;
}

.card-title {
  font-size: 16px;
  font-weight: 600;
  margin-bottom: 8px;
}

.card-summary {
  color: var(--text-secondary);
  font-size: 13px;
  margin-bottom: 12px;
}

.card-tags {
  display: flex;
  flex-wrap: wrap;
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
