select
    i.id as order_item_id,
    i.order_id,
    i.product_id,
    i.quantity,
    i.unit_price,
    coalesce(i.discount_pct, 0) as discount_pct,
    i.quantity * i.unit_price * (1 - coalesce(i.discount_pct, 0)) as line_revenue
from raw.order_items as i
