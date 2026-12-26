select
    e.product_id,
    e.product_name,
    e.category,
    sum(e.quantity) as units_sold,
    sum(e.line_revenue) as revenue,
    sum(e.line_margin) as margin,
    sum(e.line_margin) / nullif(sum(e.line_revenue), 0) as margin_pct
from int_order_items_enriched as e
group by e.product_id, e.product_name, e.category
