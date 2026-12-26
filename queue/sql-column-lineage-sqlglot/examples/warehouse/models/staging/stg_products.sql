select
    p.id as product_id,
    p.sku,
    p.name as product_name,
    p.category,
    p.unit_cost
from raw.products as p
