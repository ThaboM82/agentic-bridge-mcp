import asyncio, os, asyncpg
async def main():
    c = await asyncpg.connect(os.environ["DATABASE_URL"].replace("+asyncpg", ""))
    print(await c.fetchval("select 1"))
    await c.close()
asyncio.run(main())
