<template>
  <AppHeader />
  <main class="main-content">
    <router-view />
  </main>
</template>

<script setup lang="ts">
import { onMounted } from 'vue'
import AppHeader from '@/components/layout/AppHeader.vue'
import { useUserStore } from '@/stores/user'

const userStore = useUserStore()
onMounted(() => userStore.initUser())
</script>

<style scoped>
.main-content {
  flex: 1;
  overflow: hidden;
}
</style>
