import { createRouter, createWebHistory } from 'vue-router'

const router = createRouter({
  history: createWebHistory(),
  routes: [
    {
      path: '/',
      name: 'home',
      component: () => import('@/views/HomeView.vue')
    },
    {
      path: '/tutorials',
      name: 'tutorial-list',
      component: () => import('@/views/TutorialListView.vue')
    },
    {
      path: '/tutorials/:slug',
      name: 'tutorial',
      component: () => import('@/views/TutorialView.vue')
    },
    {
      path: '/practice',
      name: 'practice-list',
      component: () => import('@/views/PracticeListView.vue')
    },
    {
      path: '/practice/:slug',
      name: 'practice',
      component: () => import('@/views/PracticeView.vue')
    }
  ]
})

export default router
