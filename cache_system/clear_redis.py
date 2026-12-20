import redis
r = redis.from_url("redis://localhost:6379")
r.flushall()
print("🧹 Redis vidé avec succès !")