from locust import HttpUser, task, between
class BanglaGuardUser(HttpUser):
    wait_time = between(1,3)
    @task(3)
    def health(self): self.client.get("/health")
    @task
    def metrics(self): self.client.get("/api/metrics")
    @task
    def history(self): self.client.get("/api/history")
